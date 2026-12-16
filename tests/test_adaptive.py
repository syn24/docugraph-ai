"""The bounded adaptive flow: at most one follow-up search, decided by the first answer."""

import csv
import io
import json
import logging

import httpx
import pytest
from helpers import FakeOllama, evaluation_setup, hit, make_chat, reply, run_eval
from langgraph.errors import GraphRecursionError

import docugraph.adaptive as adaptive_module
import docugraph.generation.ollama as ollama_module
from docugraph.adaptive import MAX_SEARCH_PASSES, AdaptiveAnswerer, follow_up_reason
from docugraph.answering import NON_ANSWERS, KnowledgeGap, QuestionAnswerer
from docugraph.api.schemas import AnswerResponse
from docugraph.config import Settings
from docugraph.errors import ServiceResponseError, ServiceUnavailableError
from docugraph.evaluation.results import cases_csv
from docugraph.generation.answer import AnswerFormatError, AnswerGenerator, AnswerStatus
from docugraph.generation.rewrite import QueryFormatError, QueryRewriter
from docugraph.retrieval.dense import RetrievalRequest, RetrievalResult
from docugraph.retrieval.scope import SearchScope
from docugraph.services import build_answerer

QUESTION = "Which colour is the cable?"
REFUSAL = reply("insufficient_evidence", "", [])


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        now = 0.0

        def perf_counter(self):
            return self.now

    clock = Clock()
    monkeypatch.setattr(adaptive_module, "time", clock)
    monkeypatch.setattr(ollama_module, "time", clock)
    return clock


def rewrite(query: str) -> str:
    return json.dumps({"query": query})


class ScriptedOllama(FakeOllama):
    """Answers each chat request with the next reply of a script; an exception is raised."""

    def __init__(self, *contents: str | Exception) -> None:
        super().__init__()
        self.contents = list(contents)

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert self.contents, "more model calls than scripted"
        content = self.contents.pop(0)
        self.error = content if isinstance(content, Exception) else None
        if self.error is None:
            self.response = {**self.response, "message": {"role": "assistant", "content": ""}}
            self.response["message"]["content"] = content
        return super().handler(request)


class PassRetriever:
    """Returns prepared hits per search pass and records the requests."""

    def __init__(self, *passes, searched=("doc",)) -> None:
        self.passes = [hits if isinstance(hits, Exception) else list(hits) for hits in passes]
        self.requests: list[RetrievalRequest] = []
        self.scope = SearchScope(document_ids=list(searched), not_searchable=[])

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        self.requests.append(request)
        hits = self.passes[min(len(self.requests), len(self.passes)) - 1]
        if isinstance(hits, Exception):
            raise hits
        return RetrievalResult(
            question=request.question, scope=self.scope, hits=hits, elapsed_seconds=0.25
        )


FIRST = [hit("first", "The plug is black.", 10)]
SECOND = [hit("second", "The cable is blue.", 10, page=9)]


def adaptive(retriever, fake) -> AdaptiveAnswerer:
    chat = make_chat(fake)
    return AdaptiveAnswerer(
        QuestionAnswerer(retriever, AnswerGenerator(chat), 100), QueryRewriter(chat)
    )


def ask(retriever, *contents, document_ids=("doc",), limit=3):
    fake = ScriptedOllama(*contents)
    request = RetrievalRequest(question=QUESTION, document_ids=list(document_ids), limit=limit)
    return adaptive(retriever, fake).answer(request), fake


def test_answer_on_the_first_pass_stands_without_a_rewrite(caplog):
    retriever = PassRetriever(SECOND)

    with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
        result, fake = ask(retriever, reply())

    assert result.status is AnswerStatus.ANSWERED and result.text == "The cable is blue."
    assert [r.question for r in retriever.requests] == [QUESTION]
    assert len(fake.requests) == 1 and fake.contents == []
    assert "passes=1" in caplog.text and "pass 1: answer stands" in caplog.text


def test_refusal_leads_to_exactly_one_follow_up_search_with_the_same_filter(caplog):
    retriever = PassRetriever(FIRST, SECOND)

    with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
        result, fake = ask(retriever, REFUSAL, rewrite("cable colour blue"), reply())

    assert [r.question for r in retriever.requests] == [QUESTION, "cable colour blue"]
    assert all(r.document_ids == ["doc"] and r.limit == 3 for r in retriever.requests)
    # The second answer is for the user's question, from the second pass's passages.
    assert result.question == QUESTION
    assert result.status is AnswerStatus.ANSWERED
    assert [c.chunk.id for c in result.citations] == ["id-second"]
    assert result.retrieved_chunk_ids == ["id-second"]
    assert result.retrieval_seconds == pytest.approx(0.5)
    rewrite_request = fake.requests[1]
    assert QUESTION in rewrite_request["messages"][1]["content"]
    assert rewrite_request["format"]["required"] == ["query"]
    assert QUESTION in fake.requests[2]["messages"][1]["content"]
    assert "passes=2" in caplog.text and "knowledge gap not_in_sources" in caplog.text


def test_after_two_passes_a_remaining_gap_is_final():
    retriever = PassRetriever(FIRST, FIRST)

    result, fake = ask(retriever, REFUSAL, rewrite("cable colour"), REFUSAL)

    assert len(retriever.requests) == MAX_SEARCH_PASSES == 2
    assert len(fake.requests) == 3 and fake.contents == []
    assert result.gap is KnowledgeGap.NOT_IN_SOURCES
    assert result.text == NON_ANSWERS[KnowledgeGap.NOT_IN_SOURCES]


def test_step_limit_backs_up_the_pass_limit_and_is_tight(monkeypatch):
    script = (REFUSAL, rewrite("cable colour"), REFUSAL)
    ask(PassRetriever(FIRST, FIRST), *script)  # a full two-pass run fits the limit

    monkeypatch.setattr(adaptive_module, "STEP_LIMIT", adaptive_module.STEP_LIMIT - 1)
    with pytest.raises(GraphRecursionError):
        ask(PassRetriever(FIRST, FIRST), *script)


def test_unverified_citations_lead_to_a_follow_up_search():
    retriever = PassRetriever(FIRST, SECOND)

    result, _ = ask(retriever, reply(answer="Red [S9]."), rewrite("cable colour"), reply())

    assert len(retriever.requests) == 2
    assert result.status is AnswerStatus.ANSWERED and result.unknown_citations == []


def test_unverified_answer_after_the_second_pass_is_returned_as_unverified():
    retriever = PassRetriever(FIRST, SECOND)

    result, _ = ask(retriever, REFUSAL, rewrite("cable colour"), reply(answer="Red [S9]."))

    assert len(retriever.requests) == 2
    assert result.status is AnswerStatus.UNVERIFIED and result.unknown_citations == ["S9"]


def test_search_without_hits_is_retried_once():
    retriever = PassRetriever([], SECOND)

    result, fake = ask(retriever, rewrite("cable colour"), reply())

    assert len(retriever.requests) == 2
    assert len(fake.requests) == 2  # no answer call without passages, then rewrite and answer
    assert result.status is AnswerStatus.ANSWERED


def test_no_searchable_document_is_not_retried():
    retriever = PassRetriever(FIRST, searched=())

    result, fake = ask(retriever, document_ids=("pending",))

    assert result.gap is KnowledgeGap.NO_SEARCHABLE_DOCUMENTS
    assert result.model_seconds is None
    assert len(retriever.requests) == 1 and fake.requests == []


def test_rewrite_that_repeats_the_question_stops_without_a_second_search(caplog):
    retriever = PassRetriever(FIRST, SECOND)

    with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
        result, fake = ask(retriever, REFUSAL, rewrite("  which COLOUR is the  cable? "))

    assert len(retriever.requests) == 1 and len(fake.requests) == 2
    assert result.gap is KnowledgeGap.NOT_IN_SOURCES
    assert "rewrite repeats a searched query" in caplog.text


def assert_first_gap_stands(result, caplog, step):
    assert result.gap is KnowledgeGap.NOT_IN_SOURCES
    assert result.retrieved_chunk_ids == ["id-first"]
    assert f"Follow-up {step} failed; the first answer stands" in caplog.text
    assert f"follow-up {step} failed; first answer stands" in caplog.text


@pytest.mark.parametrize(
    "content",
    ['{"query": ""}', '{"text": "cable"}', "not json", httpx.ConnectError("refused")],
    ids=["empty", "wrong-field", "not-json", "unreachable"],
)
def test_failed_rewrite_returns_the_first_answer(caplog, content):
    retriever = PassRetriever(FIRST, SECOND)

    with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
        result, fake = ask(retriever, REFUSAL, content)

    assert len(retriever.requests) == 1 and fake.contents == []
    assert_first_gap_stands(result, caplog, "rewrite")


def test_rewrite_reply_error_type():
    with pytest.raises(QueryFormatError, match="not a valid search query") as error:
        QueryRewriter(make_chat(ScriptedOllama("not json"))).rewrite(QUESTION)

    assert isinstance(error.value, ServiceResponseError)


def test_failed_second_search_returns_the_first_answer(caplog):
    retriever = PassRetriever(FIRST, ServiceUnavailableError("Qdrant", "Qdrant is down"))

    with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
        result, fake = ask(retriever, REFUSAL, rewrite("cable colour"))

    assert len(retriever.requests) == 2 and fake.contents == []
    assert_first_gap_stands(result, caplog, "search")


@pytest.mark.parametrize(
    "content", ["not json", httpx.ReadTimeout("slow")], ids=["invalid", "timeout"]
)
def test_failed_second_answer_returns_the_first_answer(caplog, content):
    retriever = PassRetriever(FIRST, SECOND)

    with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
        result, fake = ask(retriever, REFUSAL, rewrite("cable colour"), content)

    assert len(retriever.requests) == 2 and fake.contents == []
    assert_first_gap_stands(result, caplog, "answer")


def test_failures_in_the_first_pass_reach_the_caller():
    with pytest.raises(ServiceUnavailableError, match="Qdrant is down"):
        ask(PassRetriever(ServiceUnavailableError("Qdrant", "Qdrant is down")))
    with pytest.raises(AnswerFormatError):
        ask(PassRetriever(FIRST), "not json")


def test_follow_up_reasons():
    retriever = PassRetriever(FIRST)
    plain = QuestionAnswerer(retriever, AnswerGenerator(make_chat(FakeOllama())), 100)
    answered = plain.answer(RetrievalRequest(question=QUESTION))
    gap = QuestionAnswerer(PassRetriever([]), AnswerGenerator(make_chat(FakeOllama())), 100).answer(
        RetrievalRequest(question=QUESTION)
    )

    assert follow_up_reason(answered) is None
    assert follow_up_reason(gap) == "knowledge gap no_matching_passages"


def test_setting_selects_the_adaptive_flow():
    chat = make_chat(FakeOllama())
    retriever = PassRetriever(FIRST)

    default = build_answerer(Settings(_env_file=None), retriever, chat)
    plain = build_answerer(Settings(_env_file=None, adaptive_search=False), retriever, chat)

    assert type(default) is AdaptiveAnswerer
    assert type(plain) is QuestionAnswerer
    assert Settings(_env_file=None).adaptive_search is True


@pytest.mark.parametrize("on", [False, True])
def test_evaluation_run_records_whether_answering_was_adaptive(tmp_path, caplog, on):
    setup = evaluation_setup(tmp_path, retrieval_mode="hybrid", adaptive_search=on)
    try:
        with caplog.at_level(logging.INFO, logger="docugraph.adaptive"):
            record = run_eval(setup)
    finally:
        setup["close"]()

    assert record.config.adaptive_search is on
    assert not [case.error for case in record.cases if case.error]
    assert caplog.text.count("Adaptive answer:") == (len(record.cases) if on else 0)


def test_answer_lists_both_passes_with_queries_sources_times_and_decisions():
    retriever = PassRetriever(FIRST, SECOND)

    result, _ = ask(retriever, REFUSAL, rewrite("cable colour blue"), reply())

    first, second = result.passes
    assert (first.query, second.query) == (QUESTION, "cable colour blue")
    assert (first.retrieved_chunk_ids, second.retrieved_chunk_ids) == (["id-first"], ["id-second"])
    assert (first.cited_chunk_ids, second.cited_chunk_ids) == ([], ["id-second"])
    assert (first.gap, second.status) == (KnowledgeGap.NOT_IN_SOURCES, AnswerStatus.ANSWERED)
    assert first.rewrite_seconds is None and second.rewrite_seconds is not None
    assert first.retrieval_seconds == second.retrieval_seconds == 0.25
    assert first.generation_seconds is not None and second.generation_seconds is not None
    model_time = first.generation_seconds + second.rewrite_seconds + second.generation_seconds
    assert result.model_seconds == pytest.approx(model_time)
    assert result.decisions == [
        "pass 1: knowledge gap not_in_sources; rewriting the query",
        "rewritten query differs; search again",
        "pass 2: answer stands",
    ]


def test_fallback_answer_lists_only_the_completed_first_pass():
    retriever = PassRetriever(FIRST, SECOND)

    result, _ = ask(retriever, REFUSAL, rewrite("cable colour"), "not json")

    [only] = result.passes
    assert only.query == QUESTION and only.gap is KnowledgeGap.NOT_IN_SOURCES
    assert result.decisions[-1] == "follow-up answer failed; first answer stands"


@pytest.mark.parametrize(
    ("contents", "search_error", "model_seconds", "retrieval_seconds", "passes"),
    [
        ((reply(),), False, 1.0, 0.25, 1),
        ((REFUSAL, rewrite(QUESTION)), False, 2.0, 0.25, 1),
        ((REFUSAL, "not json"), False, 2.0, 0.25, 1),
        ((REFUSAL, httpx.ReadTimeout("slow")), False, 2.0, 0.25, 1),
        ((REFUSAL, rewrite("cable colour")), True, 2.0, 0.5, 1),
        ((REFUSAL, rewrite("cable colour"), "not json"), False, 3.0, 0.5, 1),
        ((REFUSAL, rewrite("cable colour"), httpx.ReadTimeout("slow")), False, 3.0, 0.5, 1),
        ((REFUSAL, rewrite("cable colour"), reply()), False, 3.0, 0.5, 2),
    ],
    ids=[
        "single-pass",
        "repeated-rewrite",
        "invalid-rewrite",
        "rewrite-timeout",
        "search-failure",
        "invalid-second-answer",
        "second-answer-timeout",
        "two-passes",
    ],
)
def test_timing_totals_include_follow_up_work_even_without_a_completed_pass(
    clock, contents, search_error, model_seconds, retrieval_seconds, passes
):
    class TimedOllama(ScriptedOllama):
        def handler(self, request):
            clock.now += 1.0
            return super().handler(request)

    class TimedRetriever(PassRetriever):
        def retrieve(self, request):
            clock.now += 0.25
            return super().retrieve(request)

    second = ServiceUnavailableError("Qdrant", "Qdrant is down") if search_error else SECOND
    result = adaptive(TimedRetriever(FIRST, second), TimedOllama(*contents)).answer(
        RetrievalRequest(question=QUESTION, document_ids=["doc"])
    )

    assert result.model_seconds == pytest.approx(model_seconds)
    assert result.retrieval_seconds == pytest.approx(retrieval_seconds)
    assert len(result.passes) == passes
    if len(contents) > 1 and passes == 1:
        assert result.gap is KnowledgeGap.NOT_IN_SOURCES
        assert result.retrieved_chunk_ids == ["id-first"]
    # The API uses the totals, including time spent before fallback.
    response = AnswerResponse.from_result(result, lambda document_id: "manual.pdf")
    assert response.generation_seconds == pytest.approx(model_seconds)
    assert response.retrieval_seconds == pytest.approx(retrieval_seconds)


def test_evaluation_case_records_the_passes_and_decisions(tmp_path, monkeypatch, clock):
    handler = FakeOllama.handler

    def timed_handler(self, request):
        clock.now += 1.0
        return handler(self, request)

    monkeypatch.setattr(FakeOllama, "handler", timed_handler)
    setup = evaluation_setup(tmp_path, retrieval_mode="hybrid", adaptive_search=True)
    # Every reply is a refusal, which is also no valid rewrite: one pass, then the fallback.
    setup["ollama"].response["message"]["content"] = REFUSAL
    try:
        record = run_eval(setup)
    finally:
        setup["close"]()

    answered_from_passages = [case for case in record.cases if case.passes[0].generation_seconds]
    assert answered_from_passages
    for case in answered_from_passages:
        assert [p.query for p in case.passes] == [case.question]
        assert case.decisions[-1] == "follow-up rewrite failed; first answer stands"
        assert case.generation_seconds == pytest.approx(2.0)
    rows = {row["case_id"]: row for row in csv.DictReader(io.StringIO(cases_csv(record)))}
    for case in answered_from_passages:
        assert float(rows[case.case_id]["generation_seconds"]) == pytest.approx(2.0)


def test_api_logging_shows_application_info_lines_once():
    from docugraph.api.app import configure_logging

    configure_logging()
    configure_logging()

    package = logging.getLogger("docugraph")
    assert package.level == logging.INFO
    assert sum(getattr(h, "docugraph_api", False) for h in package.handlers) == 1
