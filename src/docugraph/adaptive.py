"""Adaptive answering: a bounded LangGraph flow with at most one follow-up search.

search -> answer -> [follow-up needed and passes left?] -> rewrite -> search -> answer -> end

A follow-up is tried when the answer is a knowledge gap that more searching might fill, or when
its citations could not be verified. The question is then rewritten into another search query,
searched once more with the same document filter, and answered from the new passages; that
answer is final. The pass limit lives in the graph state, not in the model's hands, and a step
limit on the graph backs it up.

The follow-up is optional: if Ollama or Qdrant fails during it (including a rewrite reply that
is not valid JSON), the first answer is returned and the failure is logged. Failures in the
first pass still reach the caller, because there is no answer to fall back to.
"""

import logging
import operator
import time
from typing import Annotated, Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from docugraph.answering import KnowledgeGap, QuestionAnswer, QuestionAnswerer, SearchPass
from docugraph.errors import ServiceError
from docugraph.generation.answer import AnswerStatus
from docugraph.generation.rewrite import QueryRewriter
from docugraph.retrieval.dense import RetrievalRequest, RetrievalResult

logger = logging.getLogger(__name__)

MAX_SEARCH_PASSES = 2
# LangGraph's recursion limit for a full run: search and answer per pass, one rewrite between
# passes, plus one step LangGraph counts for reaching the end. A loop past it raises an error.
STEP_LIMIT = 3 * MAX_SEARCH_PASSES

# Gaps another query might fill; with no searchable document there is nothing to search.
_RETRY_GAPS = {KnowledgeGap.NOT_IN_SOURCES, KnowledgeGap.NO_MATCHING_PASSAGES}


class FlowState(TypedDict):
    """Everything the flow knows about one question."""

    request: RetrievalRequest  # the user's question and document filter, never changed
    query: str  # search query of the next or current pass
    queries: Annotated[list[str], operator.add]  # queries searched so far, one per search
    passes: Annotated[list[SearchPass], operator.add]  # completed searches with their answers
    retrieval_seconds: float  # all searches, including a failed follow-up
    model_seconds: float | None  # all answers and rewrites, including failed attempts
    decisions: Annotated[list[str], operator.add]  # short reasons for the route taken
    retrieval: NotRequired[RetrievalResult]  # result of the latest pass
    result: NotRequired[QuestionAnswer]  # answer of the latest pass
    follow_up: NotRequired[bool]  # whether the latest answer leads to a rewrite
    stopped: NotRequired[bool]  # the follow-up failed; the first answer stands
    rewrite_seconds: NotRequired[float]  # time the rewrite of the current query took


def follow_up_reason(result: QuestionAnswer) -> str | None:
    """Why another search pass could help, or None if the answer stands."""
    if result.gap in _RETRY_GAPS:
        return f"knowledge gap {result.gap}"
    if result.status is AnswerStatus.UNVERIFIED:
        return "citations not verified"
    return None


def _same_query(left: str, right: str) -> bool:
    return " ".join(left.casefold().split()) == " ".join(right.casefold().split())


class AdaptiveAnswerer:
    """Answers like QuestionAnswerer, with one follow-up search if the first pass falls short."""

    def __init__(self, answerer: QuestionAnswerer, rewriter: QueryRewriter) -> None:
        self._answerer = answerer
        self._rewriter = rewriter
        self._graph = self._build()

    def answer(self, request: RetrievalRequest) -> QuestionAnswer:
        started = time.perf_counter()
        state: FlowState = {
            "request": request,
            "query": request.question,
            "queries": [],
            "passes": [],
            "retrieval_seconds": 0.0,
            "model_seconds": None,
            "decisions": [],
        }
        final = self._graph.invoke(state, {"recursion_limit": STEP_LIMIT})
        result = final["result"].model_copy(
            update={
                "passes": final["passes"],
                "decisions": final["decisions"],
                "retrieval_seconds": final["retrieval_seconds"],
                "model_seconds": final["model_seconds"],
            }
        )
        logger.info(
            "Adaptive answer: passes=%s queries=%r decisions=%s status=%s gap=%s elapsed=%.2fs",
            len(result.passes),
            final["queries"],
            result.decisions,
            result.status,
            result.gap,
            time.perf_counter() - started,
        )
        return result

    def _build(self):
        graph = StateGraph(FlowState)
        graph.add_node("search", self._search)
        graph.add_node("answer", self._answer)
        graph.add_node("rewrite", self._rewrite)
        graph.add_edge(START, "search")
        graph.add_conditional_edges("search", self._unless_stopped("answer"))
        graph.add_conditional_edges("answer", self._after_answer)
        graph.add_conditional_edges("rewrite", self._unless_stopped("search"))
        return graph.compile()

    @staticmethod
    def _unless_stopped(node: str):
        def route(state: FlowState) -> str:
            return END if state.get("stopped") else node

        route.__name__ = f"to_{node}_unless_stopped"
        return route

    @staticmethod
    def _stop(step: str, error: ServiceError) -> dict:
        logger.warning("Follow-up %s failed; the first answer stands: %s", step, error)
        return {"stopped": True, "decisions": [f"follow-up {step} failed; first answer stands"]}

    def _search(self, state: FlowState) -> dict:
        request = state["request"]
        query = RetrievalRequest(
            question=state["query"], document_ids=request.document_ids, limit=request.limit
        )
        if not state["queries"]:
            retrieval = self._answerer.search(query)
        else:
            started = time.perf_counter()
            try:
                retrieval = self._answerer.search(query)
            except ServiceError as error:
                return {
                    **self._stop("search", error),
                    "retrieval_seconds": state["retrieval_seconds"]
                    + (time.perf_counter() - started),
                }
        return {
            "retrieval": retrieval,
            "queries": [state["query"]],
            "retrieval_seconds": state["retrieval_seconds"] + retrieval.elapsed_seconds,
        }

    def _answer(self, state: FlowState) -> dict:
        passes = len(state["queries"])
        if passes == 1:
            result = self._answerer.answer_from(state["request"].question, state["retrieval"])
        else:
            started = time.perf_counter()
            try:
                result = self._answerer.answer_from(state["request"].question, state["retrieval"])
            except ServiceError as error:
                return {
                    **self._stop("answer", error),
                    "follow_up": False,
                    "model_seconds": (state["model_seconds"] or 0.0)
                    + (time.perf_counter() - started),
                }
        model_seconds = state["model_seconds"]
        if result.model_seconds is not None:
            model_seconds = (model_seconds or 0.0) + result.model_seconds
        reason = follow_up_reason(result)
        if reason is None:
            decision = f"pass {passes}: answer stands"
        elif passes >= MAX_SEARCH_PASSES:
            decision = f"pass {passes}: {reason}; no passes left"
        else:
            decision = f"pass {passes}: {reason}; rewriting the query"
        follow_up = reason is not None and passes < MAX_SEARCH_PASSES
        search_pass = result.passes[-1].model_copy(
            update={"rewrite_seconds": state.get("rewrite_seconds")}
        )
        return {
            "result": result,
            "passes": [search_pass],
            "model_seconds": model_seconds,
            "follow_up": follow_up,
            "decisions": [decision],
        }

    def _after_answer(self, state: FlowState) -> Literal["rewrite", "__end__"]:
        return "rewrite" if state["follow_up"] else END

    def _rewrite(self, state: FlowState) -> dict:
        started = time.perf_counter()
        try:
            rewrite = self._rewriter.rewrite(state["request"].question)
        except ServiceError as error:
            return {
                **self._stop("rewrite", error),
                "model_seconds": (state["model_seconds"] or 0.0) + (time.perf_counter() - started),
            }
        model_seconds = (state["model_seconds"] or 0.0) + rewrite.elapsed_seconds
        query = rewrite.query
        if any(_same_query(query, earlier) for earlier in state["queries"]):
            return {
                "query": query,
                "stopped": True,
                "model_seconds": model_seconds,
                "decisions": ["rewrite repeats a searched query; first answer stands"],
            }
        return {
            "query": query,
            "rewrite_seconds": rewrite.elapsed_seconds,
            "model_seconds": model_seconds,
            "decisions": ["rewritten query differs; search again"],
        }
