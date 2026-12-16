"""Shared test helpers: an offline tokenizer, a stand-in embedding model, generated PDFs,
provenance entries, retrieved chunks, evaluation cases and a stand-in Ollama server."""

import hashlib
import json
import threading

import httpx
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
)
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from docugraph.answering import QuestionAnswerer
from docugraph.api.app import Services, create_app
from docugraph.api.imports import ImportQueue
from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.evaluation.dataset import EvalCase
from docugraph.evaluation.run import RunRecord, evaluate
from docugraph.generation.answer import AnswerGenerator
from docugraph.generation.ollama import OllamaChat
from docugraph.ingestion.chunking import Chunk, ChunkSource
from docugraph.ingestion.documents import DocumentStore
from docugraph.ingestion.pipeline import Importer
from docugraph.ingestion.storage import FileStore
from docugraph.services import Components, build_answerer, build_retriever
from docugraph.vector_store import ChunkIndex, ScoredChunk


def word_tokenizer(model_max_length: int = 128) -> PreTrainedTokenizerFast:
    """Offline stand-in for the embedding tokenizer: one token per word or punctuation mark."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        model_max_length=model_max_length,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )


def text_pdf(pages: list[tuple[list[str], str]]) -> bytes:
    """A digital A4 PDF: per page, text lines from the top and a printed page number (footer)."""
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "",  # the page tree, filled in once the page objects are numbered
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    kids = []
    for lines, printed_number in pages:
        text = " ".join(f"({line}) Tj T*" for line in lines)
        stream = (
            f"BT /F1 12 Tf 16 TL 72 770 Td {text} ET "
            f"BT /F1 10 Tf 290 40 Td ({printed_number}) Tj ET"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {len(objects)} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        )
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out


def prov(page: int, top: float = 700.0) -> ProvenanceItem:
    bbox = BoundingBox(l=50, t=top, r=550, b=top - 20, coord_origin=CoordOrigin.BOTTOMLEFT)
    return ProvenanceItem(page_no=page, bbox=bbox, charspan=(0, 0))


class FakeModel:
    """Stand-in for SentenceTransformer: records calls, returns fixed-size vectors."""

    def __init__(self, dimension: int = 4) -> None:
        self.dimension = dimension
        self.calls: list[tuple[list[str], dict]] = []

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, sentences, **kwargs):
        self.calls.append((sentences, kwargs))
        return [[0.5] * self.dimension for _ in sentences]


class FakeCrossEncoder:
    """Stand-in for CrossEncoder: scores each pair with `score`, records calls."""

    def __init__(self, score=lambda question, passage: float(len(passage))) -> None:
        self.score = score
        self.calls: list[tuple[list[tuple[str, str]], dict]] = []

    def predict(self, sentences, **kwargs):
        self.calls.append((sentences, kwargs))
        return [self.score(question, passage) for question, passage in sentences]


def reply(status="answered", answer="The cable is blue.", citations=("S1",)) -> str:
    return json.dumps({"status": status, "answer": answer, "citations": list(citations)})


def hit(name: str, text: str, tokens: int, headings=("Manual", "Setup"), page=4, score=0.9):
    source = ChunkSource(
        item_ref="#/texts/0",
        label="text",
        page_no=page,
        bbox=(0, 0, 1, 1),
        coord_origin="BOTTOMLEFT",
    )
    chunk = Chunk(
        id=f"id-{name}",
        document_id="doc",
        index=0,
        headings=list(headings),
        text=text,
        embedding_text=text,
        pages=[page],
        sources=[source],
        token_count=tokens,
    )
    return ScoredChunk(chunk=chunk, score=score)


# Evaluation document IDs mapped to indexed document IDs.
IDS = {"manual-en": "doc-1", "other-en": "doc-2"}


def eval_chunk(
    index: int, text: str, pages=(4,), document_id="doc-1", headings=(), label="text"
) -> Chunk:
    source = ChunkSource(
        item_ref=f"#/{label}s/0",
        label=label,
        page_no=pages[0],
        bbox=(0, 0, 1, 1),
        coord_origin="BOTTOMLEFT",
    )
    return Chunk(
        id=f"{document_id}-{index}",
        document_id=document_id,
        index=index,
        headings=list(headings),
        text=text,
        embedding_text=text,
        pages=list(pages),
        sources=[source],
        token_count=10,
    )


def passage(quote: str, page=4, document="manual-en") -> dict:
    return {"document": document, "page": page, "quote": quote}


def eval_case(evidence=(), distractors=(), answerable=True, tags=()) -> EvalCase:
    return EvalCase(
        id="X01",
        pair="X01",
        language="en",
        question="Which cable?",
        expected_answer="The blue one.",
        answerable=answerable,
        evidence=[{"any_of": list(group)} for group in evidence],
        distractors=list(distractors),
        tags=list(tags),
        verified=True,
    )


class FakeOllama:
    """Records /api/chat requests and returns a configurable response."""

    def __init__(self, content=None, **fields):
        content = reply() if content is None else content
        self.requests: list[dict] = []
        self.response = {
            "message": {"role": "assistant", "content": content},
            "done_reason": "stop",
            "prompt_eval_count": 300,
            "eval_count": 12,
            "load_duration": 2_500_000_000,
            **fields,
        }
        self.status = 200
        # Raised instead of answering, e.g. httpx.ConnectError for a stopped server.
        self.error: Exception | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        self.requests.append(json.loads(request.content))
        if self.error is not None:
            raise self.error
        if isinstance(self.response, bytes):
            return httpx.Response(self.status, content=self.response)
        return httpx.Response(self.status, json=self.response)


def make_chat(fake: FakeOllama, num_ctx=8192, num_predict=512) -> OllamaChat:
    client = httpx.Client(
        base_url="http://ollama.test", transport=httpx.MockTransport(fake.handler)
    )
    return OllamaChat(client, "test-model", num_ctx, num_predict, 0.1, 42, "10m")


class FakeExtractor:
    """Returns a small manual; can fail or wait for a signal before returning."""

    def __init__(self) -> None:
        self.fail = False
        self.release = threading.Event()
        self.release.set()

    def __call__(self, pdf) -> DoclingDocument:
        self.release.wait(timeout=10)
        if self.fail:
            raise RuntimeError("extraction crashed")
        document = DoclingDocument(name=pdf.stem)
        document.add_heading(text="Connecting the Power", prov=prov(16))
        document.add_text(
            label=DocItemLabel.TEXT, text="Connect the blue power cable.", prov=prov(16)
        )
        return document


class FakeBackend:
    """The real FastAPI app with in-memory Qdrant, fake models and a fake Ollama server."""

    def __init__(self, tmp_path, max_upload_bytes=1 << 20):
        # Reranking is tested in test_rerank.py; the API tests use the plain search.
        self.settings = Settings(_env_file=None, data_dir=tmp_path / "data", rerank=False)
        self.engine = create_db_engine(f"sqlite:///{(tmp_path / 'db.sqlite3').as_posix()}")
        create_schema(self.engine)
        self.documents = DocumentStore(self.engine)
        self.qdrant = QdrantClient(":memory:")
        self.extractor = FakeExtractor()
        self.ollama = FakeOllama()
        self.max_upload_bytes = max_upload_bytes

    def services(self, settings):
        index = ChunkIndex(self.qdrant, "chunks")
        embedder = Embedder(FakeModel(), "test-model", "passage: ")
        importer = Importer(
            self.documents,
            FileStore(settings.documents_dir),
            index,
            self.extractor,
            embedder,
            word_tokenizer(),
            40,
        )
        imports = ImportQueue(importer, settings.uploads_dir, self.max_upload_bytes)
        answerer = QuestionAnswerer(
            build_retriever(settings, self.documents, index, embedder),
            AnswerGenerator(make_chat(self.ollama)),
            100,
        )
        try:
            yield Services(self.documents, imports, answerer, settings.retrieval_limit)
        finally:
            imports.shutdown()

    def client(self, raise_server_exceptions=True) -> TestClient:
        app = create_app(self.settings, self.services)
        return TestClient(app, raise_server_exceptions=raise_server_exceptions)

    def close(self):
        self.qdrant.close()
        self.engine.dispose()


# --- Evaluation runs ---------------------------------------------------------------

TEXTS = {b"Manual": "Connect the blue power cable.", b"Handbuch": "Das blaue Kabel anschliessen."}


class Extractor:
    """Puts the manual's sentence on PDF page 2, in the language of the generated PDF."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, pdf) -> DoclingDocument:
        self.calls += 1
        content = pdf.read_bytes()
        text = next(text for marker, text in TEXTS.items() if marker in content)
        document = DoclingDocument(name="manual")
        document.add_text(label=DocItemLabel.TEXT, text=text, prov=prov(2))
        return document


def evaluation_setup(tmp_path, retrieval_mode="dense", reranker=None, **settings_fields) -> dict:
    """An evaluation set of two generated manuals with fake models; call close() at the end.

    `settings_fields` override settings. Reranking is on exactly when a `reranker` is given;
    adaptive answering only when `adaptive_search=True` is passed."""
    manuals = tmp_path / "manuals"
    manuals.mkdir()
    files = {
        "manual-en": ("manual-en.pdf", "en", "Manual"),
        "manual-de": ("manual-de.pdf", "de", "Handbuch"),
    }
    documents = []
    for eval_id, (name, language, title) in files.items():
        content = text_pdf([([title], ""), ([TEXTS[title.encode()]], "1")])
        (manuals / name).write_bytes(content)
        documents.append(
            {
                "id": eval_id,
                "file": name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "language": language,
                "pages": 2,
            }
        )

    def case(case_id, language, quote=None, document="manual-en"):
        evidence = [{"any_of": [{"document": document, "page": 2, "quote": quote}]}]
        return {
            "id": case_id,
            "pair": case_id[:3],
            "language": language,
            "question": "Which cable?",
            "expected_answer": "The blue one." if quote else "Not in the manual.",
            "answerable": quote is not None,
            "evidence": evidence if quote else [],
            "verified": True,
        }

    eval_set = {
        "split": "development",
        "documents": documents,
        "cases": [
            case("X01", "en", "blue power cable"),
            case("X02", "en"),
            case("X01-DE", "de", "blaue Kabel", "manual-de"),
        ],
    }
    set_path = tmp_path / "dev-set.json"
    set_path.write_text(json.dumps(eval_set), encoding="utf-8")

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'db.sqlite3').as_posix()}")
    create_schema(engine)
    store = DocumentStore(engine)
    qdrant = QdrantClient(":memory:")
    index = ChunkIndex(qdrant, "chunks")
    embedder = Embedder(FakeModel(), "test-model", "passage: ")
    extractor = Extractor()
    ollama = FakeOllama()
    chat = make_chat(ollama)
    importer = Importer(
        store, FileStore(tmp_path / "documents"), index, extractor, embedder, word_tokenizer(), 40
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        chunk_max_tokens=40,
        context_max_tokens=100,
        retrieval_mode=retrieval_mode,
        qdrant_collection="chunks",
        embedding_model_path=tmp_path / "no-model",
        docling_models_path=tmp_path / "no-docling-model",
        **{"rerank": reranker is not None, "adaptive_search": False, **settings_fields},
    )
    answerer = build_answerer(
        settings, build_retriever(settings, store, index, embedder, reranker), chat
    )
    components = Components(store, index, qdrant, chat, embedder, importer, answerer)
    return {
        "set": set_path,
        "manuals": manuals,
        "components": components,
        "settings": settings,
        "extractor": extractor,
        "ollama": ollama,
        "tmp": tmp_path,
        "close": lambda: (qdrant.close(), engine.dispose()),
    }


def run_eval(setup, **kwargs) -> RunRecord:
    return evaluate(
        setup["set"],
        setup["settings"],
        setup["components"],
        setup["manuals"],
        setup["tmp"] / "assessments.json",
        **kwargs,
    )
