"""Backend components built from the settings, shared by the API and the evaluation command."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from qdrant_client import QdrantClient

from docugraph.adaptive import AdaptiveAnswerer
from docugraph.answering import Answerer, QuestionAnswerer
from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.generation.answer import AnswerGenerator
from docugraph.generation.ollama import OllamaChat
from docugraph.generation.rewrite import QueryRewriter
from docugraph.ingestion.chunking import load_tokenizer
from docugraph.ingestion.documents import DocumentStore
from docugraph.ingestion.extraction import DoclingExtractor
from docugraph.ingestion.pipeline import Importer
from docugraph.ingestion.storage import FileStore
from docugraph.retrieval.dense import DenseRetriever, Retriever
from docugraph.retrieval.hybrid import HybridRetriever
from docugraph.retrieval.rerank import Reranker, RerankingRetriever
from docugraph.startup_check import require_ready
from docugraph.vector_store import ChunkIndex


@dataclass(frozen=True)
class Components:
    documents: DocumentStore
    index: ChunkIndex
    qdrant: QdrantClient
    chat: OllamaChat
    embedder: Embedder
    importer: Importer
    answerer: Answerer


def build_retriever(
    settings: Settings,
    documents: DocumentStore,
    index: ChunkIndex,
    embedder: Embedder,
    reranker: Reranker | None = None,
) -> Retriever:
    """The retriever selected by `retrieval_mode`, wrapped by reranking if `rerank` is set."""
    prefix = settings.embedding_query_prefix
    if settings.retrieval_mode == "hybrid":
        retriever = HybridRetriever(documents, index, embedder, prefix, settings.hybrid_candidates)
    else:
        retriever = DenseRetriever(documents, index, embedder, prefix)
    if not settings.rerank:
        return retriever
    if reranker is None:
        raise ValueError("Reranking is enabled, but no reranker was given")
    return RerankingRetriever(retriever, reranker, documents, settings.rerank_candidates)


def build_answerer(settings: Settings, retriever: Retriever, chat: OllamaChat) -> Answerer:
    """One search pass, or the adaptive flow with one follow-up search if `adaptive_search`."""
    answerer = QuestionAnswerer(retriever, AnswerGenerator(chat), settings.context_max_tokens)
    if not settings.adaptive_search:
        return answerer
    return AdaptiveAnswerer(answerer, QueryRewriter(chat))


@contextmanager
def build_components(settings: Settings) -> Iterator[Components]:
    """Create the components once and close them on exit.

    Fails first with StartupCheckError if a model folder, Qdrant or Ollama is not ready.
    """
    require_ready(settings)
    with ExitStack() as stack:
        engine = create_db_engine(settings.database_url)
        stack.callback(engine.dispose)
        create_schema(engine)
        documents = DocumentStore(engine)
        client = QdrantClient(url=settings.qdrant_url)
        stack.callback(client.close)
        chat = OllamaChat.from_settings(settings)
        stack.callback(chat.close)
        index = ChunkIndex(client, settings.qdrant_collection)
        embedder = Embedder.load(settings.embedding_model_path, settings.embedding_passage_prefix)
        reranker = (
            Reranker.load(settings.reranker_model_path, settings.rerank_max_tokens)
            if settings.rerank
            else None
        )
        importer = Importer(
            documents,
            FileStore(settings.documents_dir),
            index,
            DoclingExtractor(settings.docling_models_path),
            embedder,
            load_tokenizer(settings.embedding_model_path),
            settings.chunk_max_tokens,
        )
        answerer = build_answerer(
            settings, build_retriever(settings, documents, index, embedder, reranker), chat
        )
        yield Components(documents, index, client, chat, embedder, importer, answerer)
