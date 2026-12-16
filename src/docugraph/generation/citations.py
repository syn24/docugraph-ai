"""Check the model's source citations against the sources it was actually given."""

import logging
import re
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, ConfigDict

from docugraph.generation.context import ContextSource

logger = logging.getLogger(__name__)

# One or more labels in square brackets: [S1], [S1, S3], [s2; S4].
_CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]", re.IGNORECASE)
_LABEL = re.compile(r"\s*S(\d+)\s*", re.IGNORECASE)


class CitationCheck(BaseModel):
    """Which cited labels match a given source, in order of first citation.

    A valid check only shows that every cited passage was retrieved and given to the model.
    It does not show that the passage supports the answer.
    """

    model_config = ConfigDict(frozen=True)

    cited: list[ContextSource]
    # Labels the model cited that match no given source, e.g. a made-up "S9".
    unknown_labels: list[str]

    @property
    def is_valid(self) -> bool:
        return bool(self.cited) and not self.unknown_labels

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [source.chunk.id for source in self.cited]


def cited_labels(text: str) -> list[str]:
    """Return the labels cited in an answer text, normalized ("s01" -> "S1"), without repeats."""
    labels: list[str] = []
    for match in _CITATION.finditer(text):
        for label in re.split(r"[,;]", match.group(1)):
            label = normalize_label(label)
            if label not in labels:
                labels.append(label)
    return labels


def normalize_label(label: str) -> str:
    """Normalize a label ("s01" -> "S1"); other text is returned unchanged and stays unknown."""
    match = _LABEL.fullmatch(label)
    return f"S{int(match.group(1))}" if match else label


def check_citations(labels: Iterable[str], sources: Sequence[ContextSource]) -> CitationCheck:
    """Resolve cited labels to the given sources; unknown labels are kept, not dropped."""
    by_label = {source.label: source for source in sources}
    cited: list[ContextSource] = []
    unknown: list[str] = []
    for label in map(normalize_label, labels):
        source = by_label.get(label)
        if source is None:
            if label not in unknown:
                unknown.append(label)
        elif source not in cited:
            cited.append(source)
    check = CitationCheck(cited=cited, unknown_labels=unknown)
    logger.info("Citations: chunks=%s unknown=%s", check.cited_chunk_ids, unknown)
    if unknown:
        logger.warning("Answer cites labels that were not given as sources: %s", unknown)
    return check
