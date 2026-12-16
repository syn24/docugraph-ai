"""Assemble retrieved chunks into labelled sources for the answer prompt."""

import logging
import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from docugraph.ingestion.chunking import Chunk
from docugraph.vector_store import ScoredChunk

logger = logging.getLogger(__name__)

# Matches anything a model could read as an opening or closing source tag, including
# variants with spaces or other letter case.
_SOURCE_TAG = re.compile(r"<(\s*/?\s*source\b)", re.IGNORECASE)


class ContextSource(BaseModel):
    """A chunk given to the model, with the short label the model uses to cite it."""

    model_config = ConfigDict(frozen=True)

    label: str  # "S1", "S2", ... in retrieval rank order
    chunk: Chunk
    score: float


class AnswerContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    sources: list[ContextSource]
    # Retrieved chunks left out because they did not fit into the token budget.
    omitted_chunk_ids: list[str]

    def prompt_text(self) -> str:
        return "\n\n".join(_format_source(source) for source in self.sources)


def build_context(hits: Sequence[ScoredChunk], max_tokens: int) -> AnswerContext:
    """Fill the budget in rank order; a chunk that does not fit is skipped, not cut.

    Cutting a chunk could remove the part that qualifies a statement (a model restriction,
    a table header), so a chunk is either given whole or not at all. The budget uses the
    embedding tokenizer's counts, an estimate for the answer model's tokenizer.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    sources: list[ContextSource] = []
    omitted: list[str] = []
    used = 0
    for hit in hits:
        if used + hit.chunk.token_count > max_tokens:
            omitted.append(hit.chunk.id)
            continue
        used += hit.chunk.token_count
        sources.append(
            ContextSource(label=f"S{len(sources) + 1}", chunk=hit.chunk, score=hit.score)
        )
    if omitted:
        logger.info("Context budget %s tokens: omitted chunks %s", max_tokens, omitted)
    return AnswerContext(sources=sources, omitted_chunk_ids=omitted)


def _format_source(source: ContextSource) -> str:
    lines = [f'<source id="{source.label}">']
    if source.chunk.headings:
        lines.append("Section: " + _as_data(" > ".join(source.chunk.headings), source))
    lines.extend([_as_data(source.chunk.text, source), "</source>"])
    return "\n".join(lines)


def _as_data(text: str, source: ContextSource) -> str:
    """Escape source tags so document text can neither close its block nor fake a source.

    Only the prompt text changes; the stored chunk keeps the original wording. This keeps
    the data boundary intact, but it cannot stop a model from following instructions that
    are written as plain text inside a source.
    """
    escaped, count = _SOURCE_TAG.subn(r"&lt;\1", text)
    if count:
        logger.warning("Escaped %s source tag(s) in chunk %s", count, source.chunk.id)
    return escaped
