import logging
from pathlib import Path

import pytest
from helpers import FakeOllama, hit, make_chat, reply
from pydantic import ValidationError
from qdrant_client import QdrantClient

from docugraph.answering import NON_ANSWERS, KnowledgeGap, QuestionAnswer, QuestionAnswerer
from docugraph.config import Settings
from docugraph.database import create_db_engine, create_schema
from docugraph.embeddings import Embedder
from docugraph.errors import ServiceResponseError
from docugraph.generation.answer import AnswerGenerator, AnswerStatus
from docugraph.generation.ollama import OllamaChat
from docugraph.ingestion.chunking import load_tokenizer
from docugraph.ingestion.documents import DocumentStore, ImportStatus
from docugraph.ingestion.extraction import DoclingExtractor
from docugraph.ingestion.pipeline import Importer
from docugraph.ingestion.storage import FileStore
from docugraph.retrieval.dense import DenseRetriever, RetrievalRequest, RetrievalResult
from docugraph.retrieval.scope import SearchScope
from docugraph.vector_store import ChunkIndex

MANUALS = Path("data/manuals")
# Each edition with the verified questions in its language and the expected display area.
EDITIONS = {
    "EN": ("BN81-22481A-01_WEB_G55T_EU_ENG_221130.0.pdf", "initial-questions.md", "", "697.3"),
    "DE": (
        "BN81-22481A-01_WEB_G55T_EU_DEU_221130.0.pdf",
        "initial-questions-de.md",
        "-DE",
        "697,3",
    ),
}


class FixedRetriever:
    """Returns a prepared retrieval result and records the requests."""

    def __init__(self, hits=(), searched=("doc",), not_searchable=()):
        self.requests: list[RetrievalRequest] = []
        self.hits = list(hits)
        self.scope = SearchScope(document_ids=list(searched), not_searchable=list(not_searchable))

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        self.requests.append(request)
        return RetrievalResult(
            question=request.question, scope=self.scope, hits=self.hits, elapsed_seconds=0.01
        )


def ask(retriever, content=None, max_tokens=100, document_ids=None):
    fake = FakeOllama(content)
    answerer = QuestionAnswerer(retriever, AnswerGenerator(make_chat(fake)), max_tokens)
    request = RetrievalRequest(question="Which colour?", document_ids=document_ids)
    return answerer.answer(request), fake


def test_no_completed_document_in_the_selection_is_a_gap_without_a_model_call():
    retriever = FixedRetriever(searched=(), not_searchable=("pending-doc",))

    result, fake = ask(retriever, document_ids=["pending-doc"])

    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.gap is KnowledgeGap.NO_SEARCHABLE_DOCUMENTS
    assert result.text == NON_ANSWERS[KnowledgeGap.NO_SEARCHABLE_DOCUMENTS]
    assert result.not_searchable == ["pending-doc"]
    assert result.generation is None and result.citations == []
    assert retriever.requests[0].document_ids == ["pending-doc"]
    assert fake.requests == []


def test_search_without_hits_is_a_gap_without_a_model_call():
    result, fake = ask(FixedRetriever(hits=()))

    assert result.gap is KnowledgeGap.NO_MATCHING_PASSAGES
    assert result.text == NON_ANSWERS[KnowledgeGap.NO_MATCHING_PASSAGES]
    assert result.searched_document_ids == ["doc"]
    assert fake.requests == []


def test_hits_that_do_not_fit_the_context_budget_are_a_gap(caplog):
    with caplog.at_level(logging.WARNING, logger="docugraph.answering"):
        result, fake = ask(FixedRetriever(hits=[hit("a", "long", 500)]), max_tokens=100)

    assert result.gap is KnowledgeGap.NO_MATCHING_PASSAGES
    assert result.retrieved_chunk_ids == ["id-a"]
    assert fake.requests == []
    assert "fits into the context budget" in caplog.text


def test_model_refusal_becomes_the_fixed_non_answer():
    content = reply("insufficient_evidence", "Maybe red.", ["S1"])

    result, fake = ask(FixedRetriever(hits=[hit("a", "It weighs 3 kg.", 10)]), content)

    assert result.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.gap is KnowledgeGap.NOT_IN_SOURCES
    assert result.text == NON_ANSWERS[KnowledgeGap.NOT_IN_SOURCES]
    assert "Maybe red" not in result.text
    assert result.citations == [] and result.unknown_citations == []
    assert result.retrieved_chunk_ids == ["id-a"]
    assert result.generation.status is AnswerStatus.INSUFFICIENT_EVIDENCE
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    ("content", "status"),
    [(reply(), AnswerStatus.ANSWERED), (reply(answer="Red [S9]."), AnswerStatus.UNVERIFIED)],
)
def test_answers_keep_the_model_text_status_and_citations(content, status):
    result, _ = ask(FixedRetriever(hits=[hit("a", "The cable is blue.", 10, page=7)]), content)

    assert result.status is status
    assert result.gap is None
    assert result.text == result.generation.text
    assert [(c.chunk.id, c.chunk.pages) for c in result.citations] == [("id-a", [7])]
    assert result.unknown_citations == result.generation.unknown_citations


def test_question_answer_rejects_inconsistent_gaps():
    answered, _ = ask(FixedRetriever(hits=[hit("a", "The cable is blue.", 10)]))
    gap, _ = ask(FixedRetriever(hits=()))

    def build(base, **changes):
        return QuestionAnswer.model_validate({**base.model_dump(), **changes})

    invalid = [
        (answered, {"gap": "not_in_sources"}),
        (answered, {"gap": "no_matching_passages", "status": "insufficient_evidence"}),
        (gap, {"gap": None}),
        (gap, {"text": "Probably blue."}),
        (gap, {"gap": "not_in_sources", "text": NON_ANSWERS[KnowledgeGap.NOT_IN_SOURCES]}),
    ]
    for base, changes in invalid:
        with pytest.raises(ValidationError):
            build(base, **changes)
    assert build(answered) == answered and build(gap) == gap


def evaluation_question(path: Path, question_id: str) -> str:
    """The question text of a verified evaluation case, e.g. "Q09" or "Q09-DE"."""
    for line in path.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) > 2 and cells[1] == question_id:
            return cells[2]
    raise KeyError(question_id)


@pytest.mark.integration
@pytest.mark.parametrize("edition", EDITIONS)
def test_real_manual_answers_and_refuses_the_verified_test_questions(tmp_path, edition):
    settings = Settings()
    manual_name, questions_name, suffix, display_area = EDITIONS[edition]
    manual = MANUALS / manual_name
    questions = Path("evaluation") / questions_name
    required = [manual, questions, settings.docling_models_path, settings.embedding_model_path]
    if missing := [str(p) for p in required if not p.exists()]:
        pytest.skip(f"missing local inputs: {missing}")
    client = QdrantClient(url=settings.qdrant_url)
    chat = OllamaChat.from_settings(settings)
    try:
        client.get_collections()
        chat._client.get("/api/version").raise_for_status()
    except Exception as error:  # noqa: BLE001 - any connection problem means: skip
        client.close()
        chat.close()
        pytest.skip(f"Qdrant or Ollama unavailable: {error}")
    collection = f"test-{tmp_path.name}"
    engine = create_db_engine(f"sqlite:///{(tmp_path / 'docugraph.sqlite3').as_posix()}")
    try:
        create_schema(engine)
        documents = DocumentStore(engine)
        index = ChunkIndex(client, collection)
        embedder = Embedder.load(settings.embedding_model_path, settings.embedding_passage_prefix)
        imported = Importer(
            documents,
            FileStore(tmp_path / "documents"),
            index,
            DoclingExtractor(settings.docling_models_path),
            embedder,
            load_tokenizer(settings.embedding_model_path),
            settings.chunk_max_tokens,
        ).import_file(manual)
        assert imported.document.status == ImportStatus.COMPLETED
        answerer = QuestionAnswerer(
            DenseRetriever(documents, index, embedder, settings.embedding_query_prefix),
            AnswerGenerator(chat),
            settings.context_max_tokens,
        )

        def answer(question_id, document_ids=None):
            request = RetrievalRequest(
                question=evaluation_question(questions, question_id + suffix),
                document_ids=document_ids,
            )
            return answerer.answer(request)

        # Q09 and Q10 are verified as unanswerable; Q10 retrieves a misleading passage.
        for question_id in ("Q09", "Q10"):
            refusal = answer(question_id)
            assert refusal.gap is KnowledgeGap.NOT_IN_SOURCES, (question_id, refusal.generation)
            assert refusal.retrieved_chunk_ids
        # Control: an answerable question, cited from its reference page (PDF p. 34).
        control = answer("Q06")
        assert control.status is AnswerStatus.ANSWERED, control.text
        assert display_area in control.text
        assert any(34 in c.chunk.pages for c in control.citations)
        # A document that is not imported is never searched, and the model is not asked.
        unknown = answer("Q06", document_ids=["not-imported"])
        assert unknown.gap is KnowledgeGap.NO_SEARCHABLE_DOCUMENTS
        assert unknown.generation is None
    finally:
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.close()
        chat.close()
        engine.dispose()


def test_ollama_errors_are_not_mistaken_for_a_knowledge_gap():
    fake = FakeOllama()
    fake.status = 500
    answerer = QuestionAnswerer(
        FixedRetriever(hits=[hit("a", "text", 10)]), AnswerGenerator(make_chat(fake)), 100
    )

    with pytest.raises(ServiceResponseError):
        answerer.answer(RetrievalRequest(question="Which colour?"))
