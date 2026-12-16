"""Keyword (BM25) sparse vectors for hybrid search, computed locally on the CPU.

A chunk's vector holds the BM25 term-frequency part per token; Qdrant multiplies it with the
inverse document frequency of the collection (IDF modifier of the sparse vector). A question's
vector holds weight 1 per distinct token, so the dot product is the BM25 score.

Text processing is language-neutral (docs/decisions/0004-hybrid-search.md): documents and questions
carry no language, and on the development set this matched per-language stemming at the
answer cutoff. No stemming and no stopword list; IDF down-weights frequent words.
"""

import hashlib
import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict

_TOKEN = re.compile(r"\w+")


class KeywordConfig(BaseModel):
    """Identifies how keyword vectors were made; documents and questions must use the same."""

    model_config = ConfigDict(frozen=True)

    method: Literal["bm25"] = "bm25"
    # Bump when tokenize or token_id change: stored vectors would no longer match questions.
    tokenizer_version: int = 1
    k1: float = 1.2  # term-frequency saturation
    b: float = 0.75  # length normalization
    avg_len: float = 100.0  # expected tokens per chunk (development chunks: 107 on average)


class SparseWeights(BaseModel):
    model_config = ConfigDict(frozen=True)

    indices: list[int]
    values: list[float]


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode words; digits count as words ("144", "c27g5")."""
    return _TOKEN.findall(text.lower())


def token_id(token: str) -> int:
    """Stable unsigned 32-bit ID; Python's hash() changes between processes.

    Collisions merge two tokens; at 32 bits this is rare for a manual's vocabulary.
    """
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


def _weights(by_id: dict[int, float]) -> SparseWeights:
    ordered = sorted(by_id.items())
    return SparseWeights(indices=[i for i, _ in ordered], values=[v for _, v in ordered])


def passage_weights(text: str, config: KeywordConfig) -> SparseWeights:
    """BM25 term-frequency weights of a chunk; IDF is applied by Qdrant at query time."""
    tokens = tokenize(text)
    norm = config.k1 * (1 - config.b + config.b * len(tokens) / config.avg_len)
    by_id: dict[int, float] = Counter()
    for token, count in Counter(tokens).items():
        by_id[token_id(token)] += count * (config.k1 + 1) / (count + norm)
    return _weights(by_id)


def query_weights(text: str) -> SparseWeights:
    """Weight 1 per distinct question token; empty if the text has no words."""
    return _weights({token_id(token): 1.0 for token in tokenize(text)})
