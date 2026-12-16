"""Application settings loaded from environment variables and an optional .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden via DOCUGRAPH_<FIELD_NAME>."""

    model_config = SettingsConfigDict(
        env_prefix="DOCUGRAPH_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/docugraph.sqlite3"
    qdrant_url: str = "http://127.0.0.1:6333"
    # Records the embedding model it was built with; a different model needs a new collection.
    qdrant_collection: str = "chunks"
    ollama_url: str = "http://localhost:11434"
    # Answer generation limits measured for 8 GB VRAM (docs/models.md).
    ollama_model: str = "qwen3.5:4b"
    # Ollama digest of the documented and evaluated build of the answer model (docs/models.md).
    # `ollama pull` fetches whatever build the tag points to now, so the start-up check warns
    # when the pulled build differs. Empty: no comparison.
    ollama_model_digest: str = "d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04"
    # Set per request: the Ollama app default (131072) would not fit into 8 GB VRAM.
    ollama_num_ctx: int = 8192
    ollama_num_predict: int = 512
    ollama_temperature: float = 0.1
    # Fixed sampling seed: the same prompt gives the same answer, so evaluation runs differ only
    # by what changed (without it, 13 of 44 baseline answers changed between identical runs).
    ollama_seed: int = 42
    # How long Ollama keeps the model loaded after a request (Ollama duration, e.g. "10m").
    ollama_keep_alive: str = "10m"
    # Covers a cold model load, which took about 40 s on the first request of a day.
    ollama_timeout_seconds: float = 180.0
    # Search method: "hybrid" (dense and BM25 keyword search fused with RRF) or "dense" (embedding
    # similarity only). The reviewed Step 9 development comparison favoured hybrid retrieval.
    # Every collection holds both vectors, so switching needs no re-import.
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    # Final hits per question, passed on to the answer context (up to its token budget).
    retrieval_limit: int = Field(default=5, ge=1, le=100)
    # Chunks each hybrid search branch contributes to RRF (Step 9 trial: 20).
    hybrid_candidates: int = Field(default=20, ge=1, le=100)
    # Rerank the best hits with a cross-encoder (Step 10). On by default after the reviewed
    # Step 10 comparison (the author's decision); needs the reranker model folder below.
    rerank: bool = True
    # Best search hits the reranker reorders; at least the final hits (Step 10 trial: 10).
    rerank_candidates: int = Field(default=10, ge=1, le=100)
    # Input limit of the reranker for question, document name and chunk, in its tokens; longer
    # pairs are truncated. 512 is the model limit; chunks stay below it (chunk_max_tokens).
    rerank_max_tokens: int = Field(default=512, ge=16, le=512)
    # Adaptive answering (Step 11): if the first answer is a knowledge gap or unverified,
    # rewrite the question and search exactly once more. On by default after the Step 11
    # comparison (the author's decision).
    adaptive_search: bool = True
    # Source text budget in embedding tokens; lower-ranked chunks beyond it are left out.
    context_max_tokens: int = 4000

    # Local Docling layout and table models (download command in docs/models.md); runs offline.
    docling_models_path: Path = Path("models/docling")
    # Local folder of the Sentence-Transformers embedding model (see docs/models.md).
    embedding_model_path: Path = Path("models/embeddings/multilingual-e5-small")
    # Prefix the model card requires for document passages; empty for models without one.
    embedding_passage_prefix: str = "passage: "
    # Questions use the same model, with its query prefix rather than the passage prefix.
    embedding_query_prefix: str = "query: "
    # Chunk budget including headings, measured with the embedding model's tokenizer.
    # Kept below the model limit (512 for multilingual-e5-small) to leave room for the prefix.
    chunk_max_tokens: int = 384
    # Local folder of the Sentence-Transformers cross-encoder for reranking (docs/models.md).
    reranker_model_path: Path = Path("models/rerankers/mmarco-mMiniLMv2-L12-H384-v1")

    # Largest PDF the API accepts for import.
    max_upload_mb: int = 200
    # Backend API used by the Streamlit UI; the UI reaches all business logic through it.
    api_url: str = "http://127.0.0.1:8000"
    # Evaluation run records (not versioned); written by the evaluation command, read by the API.
    runs_dir: Path = Path("runs")

    @property
    def documents_dir(self) -> Path:
        """Stored originals and extraction artifacts, one folder per document ID."""
        return self.data_dir / "documents"

    @property
    def uploads_dir(self) -> Path:
        """Uploaded PDFs waiting for their import; removed once the import has run."""
        return self.data_dir / "uploads"
