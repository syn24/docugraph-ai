"""Structure-aware chunking of Docling documents within the embedding model's token limit.

Docling's HybridChunker splits along the document structure (sections, lists, tables) and
merges small neighbouring items under the same headings. Tables are written one row per line
as "row, column = value" triplets, so every value keeps its column context and a table is only
split between rows.
"""

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
    TripletTableSerializer,
)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.base import BaseDocSerializer, SerializationResult
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownPictureSerializer
from docling_core.types.doc import DocItem, DoclingDocument, PictureItem, TableItem
from pydantic import BaseModel, ConfigDict
from transformers import AutoTokenizer, PreTrainedTokenizerBase


class ChunkTooLongError(ValueError):
    """A chunk exceeds the embedding model's input limit and would be truncated."""


class ChunkSource(BaseModel):
    """One location of a chunk's content in the PDF (a Docling provenance entry)."""

    model_config = ConfigDict(frozen=True)

    item_ref: str
    label: str
    page_no: int  # 1-based PDF page position, not the printed page number
    bbox: tuple[float, float, float, float]  # left, top, right, bottom in PDF points
    coord_origin: str


class Chunk(BaseModel):
    """A searchable piece of a document with everything needed to cite it."""

    model_config = ConfigDict(frozen=True)

    id: str
    document_id: str
    index: int
    headings: list[str]
    text: str  # chunk text without headings, for display and citation checks
    embedding_text: str  # headings + text, the input for the embedding model (without prefix)
    pages: list[int]
    sources: list[ChunkSource]
    token_count: int  # embedding_text with prefix and special tokens


def _append_footnotes(
    result: SerializationResult, item: DocItem, doc_serializer: BaseDocSerializer, **kwargs: Any
) -> SerializationResult:
    """Docling attaches footnotes to their table or figure; the default serializers drop them.

    The result is attributed to the owning item alone: HybridChunker re-serializes multi-item
    chunks item by item, and a footnote serialized on its own comes out empty.
    """
    footnotes = doc_serializer.serialize_footnotes(item=item, **kwargs)
    if not footnotes.text:
        return result
    text = "\n\n".join(part.text for part in (result, footnotes) if part.text)
    return create_ser_result(text=text, span_source=item)


class RowTripletTableSerializer(TripletTableSerializer):
    """Triplet serializer that puts each table row on its own line and keeps footnotes.

    The parent class joins all triplets of a table into one line; HybridChunker splits tables
    only at line breaks, so long tables were cut in the middle of a cell.
    """

    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        result = self._serialize_rows(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)
        return _append_footnotes(result, item, doc_serializer, **kwargs)

    def _serialize_rows(
        self,
        *,
        item: TableItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        table_df = item.export_to_dataframe(doc)
        excluded = item.self_ref in doc_serializer.get_excluded_refs(**kwargs)
        if excluded or table_df.shape[0] < 1 or table_df.shape[1] < 2:
            return super().serialize(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)

        columns = [str(column).strip() for column in table_df.columns]
        lines = []
        for row in table_df.itertuples(index=False, name=None):
            row_header = str(row[0]).strip()
            cells = [
                f"{row_header}, {columns[j]} = {value}"
                for j in range(1, len(row))
                if (value := str(row[j]).strip())
            ]
            if cells:
                lines.append(". ".join(cells) + ".")
        if not lines:
            return super().serialize(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)

        parts = []
        captions = doc_serializer.serialize_captions(item=item, **kwargs)
        if captions.text:
            parts.append(captions)
        parts.append(create_ser_result(text="\n".join(lines), span_source=item))
        return create_ser_result(text="\n\n".join(p.text for p in parts), span_source=parts)

    def get_header_and_body_lines(
        self, *, table_text: str, **kwargs: Any
    ) -> tuple[list[str], list[str]]:
        # Every row names its column, so no header needs repeating. The line chunker
        # concatenates lines as they are, so each keeps its line break.
        return [], [line + "\n" for line in table_text.split("\n") if line.strip()]


class _PictureWithFootnotesSerializer(MarkdownPictureSerializer):
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        result = super().serialize(item=item, doc_serializer=doc_serializer, doc=doc, **kwargs)
        return _append_footnotes(result, item, doc_serializer, **kwargs)


class _RowTripletDocSerializer(ChunkingDocSerializer):
    table_serializer: RowTripletTableSerializer = RowTripletTableSerializer()
    picture_serializer: _PictureWithFootnotesSerializer = _PictureWithFootnotesSerializer()
    # Docling nests text found inside figures (e.g. step-by-step assembly instructions) under
    # the picture; without traversal that text would be missing from every chunk.
    params: MarkdownParams = ChunkingDocSerializer.model_fields["params"].default.model_copy(
        update={"traverse_pictures": True}
    )


class _RowTripletSerializerProvider(ChunkingSerializerProvider):
    def get_serializer(self, doc: DoclingDocument) -> BaseDocSerializer:
        return _RowTripletDocSerializer(doc=doc)


# HybridChunker counts the tokens of whole document items to decide where to split them.
# transformers then warns that the text exceeds the model limit ("will result in indexing
# errors"), although that text is only measured and never embedded.
_TOKENIZER_LOGGER = logging.getLogger("transformers.tokenization_utils_base")
_SPLIT_MEASUREMENT_WARNING = "Token indices sequence length is longer than"


class _SplitMeasurementFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith(_SPLIT_MEASUREMENT_WARNING)


@contextmanager
def _without_split_measurement_warning() -> Iterator[None]:
    log_filter = _SplitMeasurementFilter()
    _TOKENIZER_LOGGER.addFilter(log_filter)
    try:
        yield
    finally:
        _TOKENIZER_LOGGER.removeFilter(log_filter)


def load_tokenizer(model_path: Path) -> PreTrainedTokenizerBase:
    """Load the embedding model's tokenizer from its local folder, without network access."""
    return AutoTokenizer.from_pretrained(model_path, local_files_only=True)


def chunk_document(
    document_id: str,
    extraction: DoclingDocument,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int,
    passage_prefix: str = "",
) -> list[Chunk]:
    """Split a Docling document into chunks of at most max_tokens (headings included).

    Raises ChunkTooLongError if a chunk plus prefix and special tokens would exceed the
    model's input limit, which the model would silently truncate; the import must fail instead.
    """
    model_limit = tokenizer.model_max_length
    chunker = HybridChunker(
        tokenizer=HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens),
        serializer_provider=_RowTripletSerializerProvider(),
    )
    namespace = uuid.UUID(document_id)
    # Only the chunker's measuring is quiet; chunks over the limit still fail below.
    with _without_split_measurement_warning():
        doc_chunks = list(chunker.chunk(extraction))
    chunks = []
    for index, doc_chunk in enumerate(doc_chunks):
        embedding_text = chunker.contextualize(doc_chunk)
        token_count = len(tokenizer(passage_prefix + embedding_text)["input_ids"])
        if token_count > model_limit:
            raise ChunkTooLongError(
                f"Chunk {index} of {document_id} has {token_count} tokens (limit {model_limit})"
            )
        sources = [
            ChunkSource(
                item_ref=item.self_ref,
                label=str(item.label),
                page_no=prov.page_no,
                bbox=(prov.bbox.l, prov.bbox.t, prov.bbox.r, prov.bbox.b),
                coord_origin=str(prov.bbox.coord_origin.value),
            )
            for item in doc_chunk.meta.doc_items
            for prov in item.prov
        ]
        chunks.append(
            Chunk(
                # Stable for the same document and chunking, so re-indexing overwrites points.
                id=str(uuid.uuid5(namespace, str(index))),
                document_id=document_id,
                index=index,
                headings=doc_chunk.meta.headings or [],
                text=doc_chunk.text,
                embedding_text=embedding_text,
                pages=sorted({source.page_no for source in sources}),
                sources=sources,
                token_count=token_count,
            )
        )
    return chunks
