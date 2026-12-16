"""Mapping retrieved chunks to reference passages, and the retrieval metrics built on it."""

import uuid
from pathlib import Path

import pytest
from helpers import IDS, passage
from helpers import eval_case as case
from helpers import eval_chunk as chunk

from docugraph.config import Settings
from docugraph.evaluation.dataset import load_eval_set
from docugraph.evaluation.retrieval import (
    CaseRetrieval,
    chunk_contains,
    index_gaps,
    score_case,
    summarize,
)
from docugraph.ingestion.chunking import chunk_document, load_tokenizer

ROOT = Path(__file__).resolve().parents[1]
MANUALS = ROOT / "data" / "manuals"
SETTINGS = Settings(_env_file=None)


def test_chunk_contains_needs_document_page_and_quote():
    p = case([[passage("Connect the blue cable")]]).passages()[0]
    assert chunk_contains(chunk(0, "First, connect the  blue\ncable."), p, IDS)
    assert not chunk_contains(chunk(0, "Connect the blue cable", pages=(5,)), p, IDS)
    assert not chunk_contains(chunk(0, "Connect the blue cable", document_id="doc-2"), p, IDS)
    assert not chunk_contains(chunk(0, "Connect the red cable"), p, IDS)
    # A document missing from the mapping (not indexed) never matches.
    assert not chunk_contains(chunk(0, "Connect the blue cable"), p, {})


def test_chunk_contains_compares_normalized_text_and_headings():
    soft_hyphen = case([[passage("Kühlschrank")]]).passages()[0]
    assert chunk_contains(chunk(0, "Den KÜHL\xadSCHRANK reinigen"), soft_hyphen, IDS)
    heading = case([[passage("PBP (Supported model: C34G5*T*)")]]).passages()[0]
    assert chunk_contains(
        chunk(0, "Shows two sources.", headings=["PBP (Supported model: C34G5*T*)"]), heading, IDS
    )


def test_spacing_and_dashes_may_differ_between_extractors():
    p = case([[passage("bis zu 65 W")]]).passages()[0]
    assert chunk_contains(chunk(0, "Stromversorgung PD bis zu 65W)*"), p, IDS)
    dash = case([[passage("10 °C – 40 °C")]]).passages()[0]
    assert chunk_contains(chunk(0, "Temperature: 10 °C - 40 °C"), dash, IDS)


def test_table_row_may_insert_the_column_header_between_quote_words():
    row = "Operating, P3421W = 0°C to 40°C (32°F to 104°F)."
    p = case([[passage("Operating 0°C to 40°C (32°F to 104°F)")]]).passages()[0]
    table = chunk(0, f"Temperature, P3421W = Temperature.\n{row}", label="table")
    assert chunk_contains(table, p, IDS)
    # Only table rows are read this way; in running text the words must be adjacent.
    assert not chunk_contains(chunk(0, row), p, IDS)


def test_table_row_rule_is_bounded_to_one_row_and_short_gaps():
    p = case([[passage("Processor fan 1 A")]]).passages()[0]
    near = "Processor fan, Maximum Available Current = 1 A."
    assert chunk_contains(chunk(0, near, label="table"), p, IDS)
    far = "Processor fan, Maximum Available Current at full load = 1 A."
    assert not chunk_contains(chunk(0, far, label="table"), p, IDS)
    split = "Processor fan, Maximum = 2 A.\nSystem fan, Maximum = 1 A."
    assert not chunk_contains(chunk(0, split, label="table"), p, IDS)
    wrong_order = "1 A, Current = Processor fan."
    assert not chunk_contains(chunk(0, wrong_order, label="table"), p, IDS)


def test_multi_page_chunk_contains_a_passage_on_either_page():
    p = case([[passage("continued step", page=5)]]).passages()[0]
    assert chunk_contains(chunk(0, "Step 3, continued step", pages=(4, 5)), p, IDS)


def test_score_case_ranks_each_evidence_group():
    c = case([[passage("blue cable")], [passage("press the button", page=6)]])
    hits = [
        chunk(0, "unrelated"),
        chunk(1, "Press the button.", pages=(6,)),
        chunk(2, "unrelated"),
        chunk(3, "The blue cable."),
    ]
    result = score_case(c, hits, IDS)
    assert result.group_ranks == [4, 2]
    assert result.first_rank == 2
    assert result.reciprocal_rank == 0.5
    assert [result.recall_at(k) for k in (1, 3, 5)] == [0.0, 0.5, 1.0]
    assert [result.complete_at(k) for k in (1, 3, 5)] == [False, False, True]


def test_any_passage_of_a_group_is_enough():
    c = case([[passage("on page four"), passage("on page nine", page=9)]])
    result = score_case(c, [chunk(0, "x"), chunk(1, "On page nine.", pages=(9,))], IDS)
    assert result.group_ranks == [2]


def test_evidence_not_retrieved_has_no_rank():
    result = score_case(case([[passage("blue cable")]]), [chunk(0, "red cable")], IDS)
    assert result.group_ranks == [None]
    assert result.reciprocal_rank == 0.0
    assert not result.complete_at(5)


def test_distractor_rank_is_reported():
    c = case([[passage("blue cable")]], distractors=[passage("red cable", page=7)])
    hits = [chunk(0, "The red cable.", pages=(7,)), chunk(1, "The blue cable.")]
    result = score_case(c, hits, IDS)
    assert (result.distractor_rank, result.first_rank) == (1, 2)


def test_unanswerable_case_is_not_scored_for_retrieval():
    with pytest.raises(ValueError, match="unanswerable"):
        score_case(case(answerable=False), [chunk(0, "x")], IDS)


def test_index_gaps_find_evidence_missing_from_every_chunk():
    c = case([[passage("blue cable")], [passage("-4 °F – 113 °F", page=34)]])
    indexed = [
        chunk(0, "The blue cable."),
        chunk(1, "Storage -20 °C – 45 °C (-4 °F –", pages=(34,)),
    ]
    assert index_gaps(c, indexed, IDS) == [1]


def result(case_id: str, ranks, gaps=(), retrieved=5) -> CaseRetrieval:
    return CaseRetrieval(
        case_id=case_id,
        language="en",
        tags=[],
        retrieved=retrieved,
        group_ranks=list(ranks),
        extraction_gaps=list(gaps),
    )


def test_summary_averages_scorable_cases_and_lists_extraction_gaps():
    summary = summarize(
        [
            result("A", [1]),
            result("B", [3, None]),
            result("C", [None]),
            result("D", [None], gaps=[0]),
        ]
    )
    assert summary.cases == 3
    assert summary.extraction_gaps == ["D"]
    assert summary.recall_at == {
        1: pytest.approx(1 / 3),
        3: pytest.approx(0.5),
        5: pytest.approx(0.5),
    }
    assert summary.complete_at == {
        1: pytest.approx(1 / 3),
        3: pytest.approx(1 / 3),
        5: pytest.approx(1 / 3),
    }
    assert summary.mrr == pytest.approx((1 + 1 / 3 + 0) / 3)


def test_summary_of_no_scorable_cases_is_zero():
    summary = summarize([result("D", [None], gaps=[0])], cutoffs=(1,))
    assert (summary.cases, summary.recall_at, summary.mrr) == (0, {1: 0.0}, 0.0)


@pytest.mark.integration
def test_every_development_quote_maps_to_a_real_chunk_except_known_extraction_losses():
    dev = load_eval_set(ROOT / "evaluation" / "dev-set.json")
    missing = [d.file for d in dev.documents if not (MANUALS / d.file).exists()]
    if missing or not SETTINGS.docling_models_path.is_dir():
        pytest.skip(f"PDFs or models missing: {missing or SETTINGS.docling_models_path}")
    from docugraph.ingestion.extraction import DoclingExtractor

    extract = DoclingExtractor(SETTINGS.docling_models_path)
    tokenizer = load_tokenizer(SETTINGS.embedding_model_path)
    ids = {d.id: str(uuid.uuid5(uuid.NAMESPACE_URL, d.id)) for d in dev.documents}
    indexed = [
        chunk
        for d in dev.documents
        for chunk in chunk_document(
            ids[d.id],
            extract(MANUALS / d.file),
            tokenizer,
            SETTINGS.chunk_max_tokens,
            SETTINGS.embedding_passage_prefix,
        )
    ]

    gaps = {c.id for c in dev.cases if c.answerable and index_gaps(c, indexed, ids)}
    # Docling drops "113 °F)" from the Samsung p. 34 table (docs/test-documents.md).
    assert gaps == {"Q07", "Q07-DE"}
    assert all("extraction_loss" in dev_case.tags for dev_case in dev.cases if dev_case.id in gaps)
    for distractor_case in dev.cases:
        for distractor in distractor_case.distractors:
            assert any(chunk_contains(c, distractor, ids) for c in indexed), distractor
