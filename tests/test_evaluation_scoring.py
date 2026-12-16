"""Answer scoring: refusals, source support, assessments and the combined outcome."""

import json

import pytest
from helpers import IDS, eval_case, eval_chunk, passage
from pydantic import ValidationError

from docugraph.answering import NON_ANSWERS, KnowledgeGap, QuestionAnswer
from docugraph.evaluation.scoring import (
    AnswerAssessment,
    Assessments,
    Outcome,
    Response,
    Support,
    load_assessments,
    reassess,
    score_answer,
    summarize_scores,
)
from docugraph.generation.answer import AnswerStatus, GeneratedAnswer
from docugraph.generation.context import ContextSource

BLUE = eval_chunk(0, "Connect the blue cable.")
STAND = eval_chunk(1, "Attach the stand.", pages=(9,))
RED = eval_chunk(2, "Connect the red cable.", pages=(7,))
CABLE = eval_case(
    [[passage("blue cable")], [passage("Attach the stand", page=9)]],
    distractors=[passage("red cable", page=7)],
)
UNANSWERABLE = eval_case(answerable=False)
DATASET_SHA256 = "0" * 64
NONE = Assessments(dataset_sha256=DATASET_SHA256)


def sources(*chunks) -> list[ContextSource]:
    return [ContextSource(label=f"S{i}", chunk=c, score=0.9) for i, c in enumerate(chunks, 1)]


def answer(text="Use the blue cable, then attach the stand.", cited=(0, 1), given=(BLUE, STAND)):
    given = sources(*given)
    citations = [given[i] for i in cited]
    status = AnswerStatus.ANSWERED if citations else AnswerStatus.UNVERIFIED
    generation = GeneratedAnswer(
        question="Which cable?",
        status=status,
        text=text,
        citations=citations,
        sources=given,
        omitted_chunk_ids=[],
        model="model",
        truncated=False,
        prompt_tokens=100,
        output_tokens=20,
        load_seconds=0.0,
        elapsed_seconds=0.5,
    )
    return _result(status, text, None, citations, generation)


def refusal(given=(BLUE, STAND), gap=KnowledgeGap.NOT_IN_SOURCES):
    generation = None
    if gap is KnowledgeGap.NOT_IN_SOURCES:
        generation = GeneratedAnswer(
            question="Which cable?",
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            text="",
            citations=[],
            sources=sources(*given),
            omitted_chunk_ids=[],
            model="model",
            truncated=False,
            prompt_tokens=100,
            output_tokens=5,
            load_seconds=0.0,
            elapsed_seconds=0.3,
        )
    return _result(AnswerStatus.INSUFFICIENT_EVIDENCE, NON_ANSWERS[gap], gap, [], generation)


def _result(status, text, gap, citations, generation) -> QuestionAnswer:
    return QuestionAnswer(
        question="Which cable?",
        status=status,
        text=text,
        gap=gap,
        citations=citations,
        unknown_citations=[],
        searched_document_ids=["doc-1"],
        not_searchable=[],
        retrieved_chunk_ids=[],
        retrieval_seconds=0.1,
        model_seconds=generation.elapsed_seconds if generation else None,
        generation=generation,
    )


def assessed(verdict="correct", text="Use the blue cable, then attach the stand.", by="author"):
    return Assessments(
        [
            AnswerAssessment(
                case_id="X01",
                answer=text,
                verdict=verdict,
                assessor=by,
                dataset_sha256=DATASET_SHA256,
            )
        ],
        dataset_sha256=DATASET_SHA256,
    )


def test_refusing_an_unanswerable_question_is_correct():
    for gap in KnowledgeGap:
        score = score_answer(UNANSWERABLE, refusal(gap=gap), IDS, NONE)
        assert (score.response, score.outcome) == (Response.REFUSED, Outcome.CORRECT_REFUSAL)
        assert score.support is None and score.evidence_in_context is None


def test_answering_an_unanswerable_question_is_an_error_without_assessment():
    for result in (answer(), answer(cited=())):
        score = score_answer(UNANSWERABLE, result, IDS, NONE)
        assert score.outcome is Outcome.ANSWERED_UNANSWERABLE
        assert score.assessment is None


def test_refusing_an_answerable_question_is_a_false_refusal():
    score = score_answer(CABLE, refusal(), IDS, assessed())
    assert score.outcome is Outcome.FALSE_REFUSAL
    assert score.evidence_in_context is True  # the model had the evidence: a generation error
    score = score_answer(CABLE, refusal(given=(RED,)), IDS, NONE)
    assert score.evidence_in_context is False  # the search missed it: a retrieval error


def test_no_passages_found_means_no_evidence_in_context():
    score = score_answer(CABLE, refusal(gap=KnowledgeGap.NO_MATCHING_PASSAGES), IDS, NONE)
    assert (score.outcome, score.evidence_in_context) == (Outcome.FALSE_REFUSAL, False)


def test_source_support_counts_evidence_groups_in_cited_chunks():
    assert score_answer(CABLE, answer(), IDS, NONE).support is Support.COMPLETE
    assert score_answer(CABLE, answer(cited=(0,)), IDS, NONE).support is Support.PARTIAL
    given = (RED, BLUE, STAND)
    assert score_answer(CABLE, answer(cited=(0,), given=given), IDS, NONE).support is Support.NONE
    assert score_answer(CABLE, answer(cited=()), IDS, NONE).support is Support.NONE


def test_citing_a_distractor_is_flagged():
    score = score_answer(CABLE, answer(cited=(0, 1, 2), given=(BLUE, STAND, RED)), IDS, NONE)
    assert score.cited_distractor
    assert not score_answer(CABLE, answer(), IDS, NONE).cited_distractor


def test_unassessed_answer_is_pending():
    assert score_answer(CABLE, answer(), IDS, NONE).outcome is Outcome.PENDING
    other_text = assessed(text="The red one.")
    assert score_answer(CABLE, answer(), IDS, other_text).outcome is Outcome.PENDING


def test_assessment_matches_the_normalized_answer_text():
    reworded = answer(text="Use the blue cable,\nthen attach  the stand.")
    score = score_answer(CABLE, reworded, IDS, assessed())
    assert score.assessment is not None and score.outcome is Outcome.CORRECT


def test_correct_needs_status_answered_and_complete_source_support():
    assert score_answer(CABLE, answer(), IDS, assessed()).outcome is Outcome.CORRECT
    partial_support = score_answer(CABLE, answer(cited=(0,)), IDS, assessed())
    assert partial_support.outcome is Outcome.CORRECT_UNSUPPORTED
    unverified = score_answer(CABLE, answer(cited=()), IDS, assessed())
    assert (unverified.response, unverified.outcome) == (
        Response.UNVERIFIED,
        Outcome.CORRECT_UNSUPPORTED,
    )


def test_partial_and_wrong_verdicts_are_the_outcome_whatever_the_sources():
    assert score_answer(CABLE, answer(), IDS, assessed("partial")).outcome is Outcome.PARTIAL
    assert score_answer(CABLE, answer(), IDS, assessed("wrong")).outcome is Outcome.WRONG


def test_reassessing_a_stored_score_uses_the_new_assessments():
    pending = score_answer(CABLE, answer(), IDS, NONE)
    assert reassess(pending, assessed()).outcome is Outcome.CORRECT
    assert reassess(pending, assessed("wrong")).assessment.verdict == "wrong"
    unsupported = score_answer(CABLE, answer(cited=(0,)), IDS, NONE)
    assert reassess(unsupported, assessed()).outcome is Outcome.CORRECT_UNSUPPORTED
    gap = score_answer(CABLE, answer(), IDS, NONE, extraction_gap=True)
    assert reassess(gap, assessed()).outcome is Outcome.EXTRACTION_GAP
    refused = score_answer(UNANSWERABLE, refusal(), IDS, NONE)
    assert reassess(refused, assessed()) == refused


def test_extraction_gap_is_scored_separately():
    for result in (answer(), refusal()):
        score = score_answer(CABLE, result, IDS, assessed(), extraction_gap=True)
        assert score.outcome is Outcome.EXTRACTION_GAP


def test_an_answer_cannot_be_assessed_twice():
    first = AnswerAssessment(case_id="X01", answer="Blue.", verdict="correct", assessor="author")
    second = first.model_copy(update={"answer": " blue. ", "verdict": "wrong"})
    with pytest.raises(ValueError, match="assessed twice"):
        Assessments([first, second], dataset_sha256=DATASET_SHA256)
    with pytest.raises(ValidationError):
        AnswerAssessment(case_id="X01", answer="Blue.", verdict="maybe", assessor="author")


def test_assessments_load_from_json_and_a_missing_file_is_empty(tmp_path):
    path = tmp_path / "assessments.json"
    assert load_assessments(path, DATASET_SHA256).find("X01", "Blue.") is None
    items = [
        {
            "case_id": "X01",
            "answer": "Blue.",
            "verdict": "partial",
            "assessor": "claude-code",
            "dataset_sha256": DATASET_SHA256,
        }
    ]
    path.write_text(json.dumps(items), encoding="utf-8")
    assert load_assessments(path, DATASET_SHA256).find("X01", "blue.").verdict == "partial"


def test_verdicts_are_isolated_by_dataset_version_and_unversioned_ones_are_ignored():
    old = AnswerAssessment(
        case_id="X01",
        answer="Blue.",
        verdict="correct",
        assessor="author",
        dataset_sha256=DATASET_SHA256,
    )
    new = old.model_copy(update={"dataset_sha256": "1" * 64, "verdict": "wrong"})
    legacy = old.model_copy(update={"dataset_sha256": None})
    items = [old, new, legacy]
    assert Assessments(items, dataset_sha256=DATASET_SHA256).find("X01", "Blue.") == old
    assert Assessments(items, dataset_sha256="1" * 64).find("X01", "Blue.") == new
    assert Assessments(items, dataset_sha256="2" * 64).find("X01", "Blue.") is None


def test_summary_rates_and_assessor_kinds():
    scores = [
        score_answer(UNANSWERABLE, refusal(), IDS, NONE),
        score_answer(UNANSWERABLE, answer(), IDS, NONE),
        score_answer(CABLE, answer(), IDS, assessed()),
        score_answer(CABLE, answer(cited=(0,)), IDS, assessed("wrong", by="claude-code")),
        score_answer(CABLE, refusal(), IDS, NONE),
        score_answer(CABLE, answer(), IDS, NONE, extraction_gap=True),
    ]
    summary = summarize_scores(scores)
    assert (summary.cases, summary.unanswerable, summary.answerable) == (6, 2, 3)
    assert summary.outcomes[Outcome.CORRECT] == 1
    assert summary.outcomes[Outcome.PENDING] == 0
    assert summary.correct_refusal_rate == 0.5
    assert summary.false_refusal_rate == pytest.approx(1 / 3)
    assert summary.complete_support_rate == 0.5
    assert summary.correct_rate == pytest.approx(1 / 3)
    assert (summary.manual_assessments, summary.model_based_assessments) == (1, 1)


def test_summary_without_cases_of_a_kind_has_no_rate():
    summary = summarize_scores([score_answer(UNANSWERABLE, refusal(), IDS, NONE)])
    assert summary.correct_refusal_rate == 1.0
    assert summary.false_refusal_rate is None and summary.correct_rate is None
