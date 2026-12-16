import logging
import uuid
from pathlib import Path

import pytest
from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    TableCell,
    TableData,
)
from helpers import prov, text_pdf, word_tokenizer

from docugraph.config import Settings
from docugraph.ingestion.chunking import ChunkTooLongError, chunk_document, load_tokenizer
from docugraph.ingestion.extraction import DoclingExtractor

DOCUMENT_ID = "6f1c2a7e-0d4b-4c39-9a51-3e8f5b2d7c10"
E5_PATH = Settings(_env_file=None).embedding_model_path
DOCLING_PATH = Settings(_env_file=None).docling_models_path


def table_data(rows: list[list[str]]) -> TableData:
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=r,
            end_row_offset_idx=r + 1,
            start_col_offset_idx=c,
            end_col_offset_idx=c + 1,
            column_header=r == 0,
            row_header=c == 0 and r > 0,
        )
        for r, row in enumerate(rows)
        for c, text in enumerate(row)
    ]
    return TableData(table_cells=cells, num_rows=len(rows), num_cols=len(rows[0]))


def chunk(document: DoclingDocument, max_tokens: int = 40, **kwargs):
    return chunk_document(DOCUMENT_ID, document, word_tokenizer(), max_tokens, **kwargs)


def test_chunks_carry_document_id_index_and_stable_ids():
    document = DoclingDocument(name="manual")
    document.add_heading(text="Safety", prov=prov(4))
    document.add_text(label=DocItemLabel.TEXT, text="Do not open the cover.", prov=prov(4, 600))

    first = chunk(document)
    second = chunk(document)

    assert [c.index for c in first] == list(range(len(first)))
    assert all(c.document_id == DOCUMENT_ID for c in first)
    assert all(uuid.UUID(c.id).version == 5 for c in first)
    assert [c.id for c in first] == [c.id for c in second]
    assert len({c.id for c in first}) == len(first)


def test_section_heading_goes_into_headings_and_embedding_text():
    document = DoclingDocument(name="manual")
    document.add_heading(text="Connecting the Power", prov=prov(16))
    document.add_text(
        label=DocItemLabel.TEXT, text="Connect the adapter first.", prov=prov(16, 600)
    )

    [only] = chunk(document)

    assert only.headings == ["Connecting the Power"]
    assert only.text == "Connect the adapter first."
    assert only.embedding_text == "Connecting the Power\nConnect the adapter first."


def test_pages_and_all_provenance_entries_are_kept():
    document = DoclingDocument(name="manual")
    document.add_heading(text="Warnings", prov=prov(4))
    item = document.add_text(label=DocItemLabel.TEXT, text="Keep away from water.", prov=prov(4))
    item.prov.append(prov(4, 300))  # Docling can report one item twice on a page
    document.add_text(label=DocItemLabel.TEXT, text="Unplug during storms.", prov=prov(5))

    [only] = chunk(document)

    assert only.pages == [4, 5]
    item_sources = [s for s in only.sources if s.item_ref == item.self_ref]
    assert [s.bbox for s in item_sources] == [(50, 700, 550, 680), (50, 300, 550, 280)]
    assert {s.coord_origin for s in only.sources} == {"BOTTOMLEFT"}


def test_long_text_is_split_within_the_token_budget():
    document = DoclingDocument(name="manual")
    document.add_heading(text="Troubleshooting", prov=prov(32))
    for i in range(12):
        sentence = f"Symptom {i} has a remedy that takes several words to describe here."
        document.add_text(label=DocItemLabel.TEXT, text=sentence, prov=prov(32))

    chunks = chunk(document, max_tokens=40, passage_prefix="passage: ")

    assert len(chunks) > 1
    tokenizer = word_tokenizer()
    for c in chunks:
        assert len(tokenizer.tokenize(c.embedding_text)) <= 40
        assert c.token_count == len(tokenizer("passage: " + c.embedding_text)["input_ids"])
        assert c.embedding_text.startswith("Troubleshooting\n")


def test_table_rows_are_triplets_and_split_only_between_rows():
    document = DoclingDocument(name="manual")
    document.add_heading(text="General", prov=prov(34))
    rows = [["", "C27", "C32", "C34"]] + [
        [f"Spec {i}", f"{i}.1 mm", f"{i}.2 mm", f"{i}.3 mm"] for i in range(12)
    ]
    document.add_table(data=table_data(rows), prov=prov(34))

    chunks = chunk(document, max_tokens=60)

    assert len(chunks) > 1
    lines = [line for c in chunks for line in c.text.splitlines() if line.strip()]
    expected = [
        f"Spec {i}, C27 = {i}.1 mm. Spec {i}, C32 = {i}.2 mm. Spec {i}, C34 = {i}.3 mm."
        for i in range(12)
    ]
    assert lines == expected
    assert all(c.headings == ["General"] and c.pages == [34] for c in chunks)


def test_table_and_figure_footnotes_and_figure_text_are_included():
    document = DoclingDocument(name="manual")
    document.add_heading(text="Ports", prov=prov(15))
    table = document.add_table(data=table_data([["Port", "Use"], ["DP IN", "PC"]]), prov=prov(15))
    table_note = document.add_text(
        label=DocItemLabel.FOOTNOTE, text="Use a certified cable.", prov=prov(15), parent=table
    )
    table.footnotes.append(table_note.get_ref())
    picture = document.add_picture(prov=prov(15, 400))
    document.add_text(
        label=DocItemLabel.TEXT, text="Tighten the screw.", prov=prov(15, 380), parent=picture
    )
    # Two footnotes, as on the real p. 15: multi-item chunks are re-serialized item by item.
    for note in ["Audio is not supported.", "Resolution may be limited."]:
        footnote = document.add_text(
            label=DocItemLabel.FOOTNOTE, text=note, prov=prov(15), parent=picture
        )
        picture.footnotes.append(footnote.get_ref())

    text = "\n".join(c.text for c in chunk(document, max_tokens=200))

    for expected in [
        "DP IN, Use = PC.",
        "Use a certified cable.",
        "Tighten the screw.",
        "Audio is not supported.",
        "Resolution may be limited.",
    ]:
        assert text.count(expected) == 1, expected


class Recorder(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def test_measuring_long_items_does_not_log_a_misleading_length_warning():
    # The chunker counts this item's 300 tokens (over the limit of 128) before splitting it.
    document = DoclingDocument(name="manual")
    document.add_text(label=DocItemLabel.TEXT, text=" ".join(["word"] * 300), prov=prov(1))
    tokenizer_logger = logging.getLogger("transformers.tokenization_utils_base")
    recorder = Recorder()
    tokenizer_logger.addHandler(recorder)
    try:
        chunks = chunk_document(DOCUMENT_ID, document, word_tokenizer(128), 40, "passage: ")
        assert not [m for m in recorder.messages if m.startswith("Token indices")]
        assert len(chunks) > 1 and all(c.token_count <= 128 for c in chunks)

        # The filter applies only while chunking.
        word_tokenizer(128)(" ".join(["word"] * 300))
        assert [m for m in recorder.messages if m.startswith("Token indices")]
    finally:
        tokenizer_logger.removeHandler(recorder)


def test_chunk_over_the_model_limit_is_rejected():
    document = DoclingDocument(name="manual")
    document.add_text(label=DocItemLabel.TEXT, text="one two three four five", prov=prov(1))
    tokenizer = word_tokenizer(model_max_length=8)

    with pytest.raises(ChunkTooLongError):
        chunk_document(DOCUMENT_ID, document, tokenizer, 8, passage_prefix="passage prefix:")


def test_passage_prefix_with_trailing_space_survives_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCUGRAPH_EMBEDDING_PASSAGE_PREFIX", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text('DOCUGRAPH_EMBEDDING_PASSAGE_PREFIX="passage: "\n', encoding="utf-8")

    assert Settings(_env_file=env_file).embedding_passage_prefix == "passage: "


@pytest.mark.integration
@pytest.mark.skipif(not Path(E5_PATH).is_dir(), reason="embedding model not downloaded")
def test_real_tokenizer_keeps_chunks_within_the_model_limit():
    tokenizer = load_tokenizer(E5_PATH)
    document = DoclingDocument(name="manual")
    document.add_heading(text="Spezifikationen", prov=prov(34))
    for i in range(60):
        document.add_text(
            label=DocItemLabel.TEXT, text=f"Lagertemperatur {i}: -20 °C – 45 °C.", prov=prov(34)
        )

    chunks = chunk_document(DOCUMENT_ID, document, tokenizer, 384, "passage: ")

    assert tokenizer.model_max_length == 512
    assert len(chunks) > 1
    assert all(c.token_count <= 512 for c in chunks)


@pytest.mark.integration
@pytest.mark.skipif(not Path(DOCLING_PATH).is_dir(), reason="Docling models not downloaded")
def test_real_extraction_keeps_pdf_page_positions_not_printed_page_numbers(tmp_path):
    # The manuals print the PDF position as page number; here they differ, as in many books.
    pdf = tmp_path / "offset.pdf"
    pdf.write_bytes(
        text_pdf(
            [
                (["Product Manual"], ""),
                (["Contents", "Specifications ... 1"], "i"),
                (["Specifications", "The stand is 697.3 mm tall."], "1"),
            ]
        )
    )

    document = DoclingExtractor(DOCLING_PATH)(pdf)
    chunks = chunk_document(DOCUMENT_ID, document, word_tokenizer(), 100, "passage: ")

    stand = next(chunk for chunk in chunks if "697.3 mm" in chunk.text)
    assert stand.pages == [3]
    assert {source.page_no for source in stand.sources} == {3}
