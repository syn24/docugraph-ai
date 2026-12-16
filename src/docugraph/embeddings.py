"""Dense embeddings with a local Sentence-Transformers model on the CPU."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class EmbeddingConfig(BaseModel):
    """Identifies how vectors were made; documents and questions must use the same config."""

    model_config = ConfigDict(frozen=True)

    model: str
    dimension: int
    passage_prefix: str


class EncoderModel(Protocol):
    """The part of SentenceTransformer that Embedder uses; lets tests pass a stand-in."""

    def encode(self, sentences: list[str], **kwargs) -> Sequence[Sequence[float]]: ...

    def get_embedding_dimension(self) -> int | None: ...


class Embedder:
    def __init__(self, model: EncoderModel, model_name: str, passage_prefix: str) -> None:
        dimension = model.get_embedding_dimension()
        if not dimension:
            raise ValueError(f"Embedding model {model_name} reports no output dimension")
        self._model = model
        self.config = EmbeddingConfig(
            model=model_name, dimension=dimension, passage_prefix=passage_prefix
        )

    @classmethod
    def load(cls, model_path: Path, passage_prefix: str) -> "Embedder":
        """Load the model from its local folder on the CPU; no download."""
        from sentence_transformers import SentenceTransformer

        if not model_path.is_dir():
            raise FileNotFoundError(f"Embedding model folder not found: {model_path}")
        model = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)
        return cls(model, model_name=model_path.name, passage_prefix=passage_prefix)

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        """Embed document passages with the model's passage prefix, normalized for cosine."""
        if not texts:
            return []
        vectors = self._model.encode(
            [self.config.passage_prefix + text for text in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_query(self, question: str, query_prefix: str) -> list[float]:
        """Embed a question with the same model and normalization as document passages."""
        if not question.strip():
            raise ValueError("Question must not be blank")
        vectors = self._model.encode(
            [query_prefix + question], normalize_embeddings=True, convert_to_numpy=True
        )
        return [float(value) for value in vectors[0]]
