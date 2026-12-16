"""FastAPI application: document import, import status, document list and questions.

Start with `uv run uvicorn docugraph.api.app:app`. Run a single process: imports and
startup recovery assume that no other process imports at the same time.
"""

import logging
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request, Response, UploadFile
from fastapi import status as http_status

from docugraph.answering import Answerer
from docugraph.api.errors import register_error_handlers
from docugraph.api.imports import ImportQueue
from docugraph.api.schemas import AnswerResponse, ImportResponse, QuestionRequest
from docugraph.config import Settings
from docugraph.evaluation.results import RunOverview, RunStore, cases_csv
from docugraph.evaluation.run import RunRecord
from docugraph.ingestion.documents import (
    DocumentRecord,
    DocumentStore,
    ImportStatus,
)
from docugraph.retrieval.dense import RetrievalRequest
from docugraph.services import build_components
from docugraph.startup_check import StartupCheckError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Services:
    documents: DocumentStore
    imports: ImportQueue
    answerer: Answerer
    retrieval_limit: int  # final hits per question (DOCUGRAPH_RETRIEVAL_LIMIT)


ServicesFactory = Callable[[Settings], Iterator[Services]]


def build_services(settings: Settings) -> Iterator[Services]:
    """Create the components once per process and close them at shutdown.

    Fails first with StartupCheckError if a model folder, Qdrant or Ollama is not ready.
    """
    with build_components(settings) as components:
        imports = ImportQueue(
            components.importer, settings.uploads_dir, settings.max_upload_mb << 20
        )
        try:
            yield Services(
                components.documents, imports, components.answerer, settings.retrieval_limit
            )
        finally:
            imports.shutdown()


class _StartupCheckMessage:
    """Report a failed start-up check by its message instead of Starlette's traceback.

    Starlette sends the formatted traceback as the lifespan failure message, which uvicorn
    prints. Other startup errors keep their traceback.
    """

    def __init__(self, app, failures: list[str]) -> None:
        self.app = app
        self.failures = failures

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return

        async def send_message(message) -> None:
            if message["type"] == "lifespan.startup.failed" and self.failures:
                message = {**message, "message": self.failures[-1]}
            await send(message)

        await self.app(scope, receive, send_message)


def create_app(
    settings: Settings | None = None, services_factory: ServicesFactory = build_services
) -> FastAPI:
    startup_failures: list[str] = []

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        startup_failures.clear()
        app_settings = settings or Settings()
        app.state.runs = RunStore(app_settings.runs_dir)
        factory = services_factory(app_settings)
        try:
            app.state.services = next(factory)
        except StartupCheckError as error:
            startup_failures.append(str(error))
            raise
        try:
            yield
        finally:
            factory.close()

    app = FastAPI(title="DocuGraph AI", lifespan=lifespan)

    def services(request: Request) -> Services:
        return request.app.state.services

    register_error_handlers(app)
    app.add_middleware(_StartupCheckMessage, failures=startup_failures)

    @app.post("/documents", status_code=http_status.HTTP_202_ACCEPTED)
    def import_document(file: UploadFile, request: Request, response: Response) -> ImportResponse:
        """Register a PDF and import it in the background; poll its status by ID.

        202 when an import was started, 200 for content that is already imported or queued.
        """
        result = services(request).imports.submit(file.file, file.filename)
        if result.duplicate:
            response.status_code = http_status.HTTP_200_OK
        return ImportResponse(document=result.document, duplicate=result.duplicate)

    @app.get("/documents")
    def list_documents(
        request: Request, status: ImportStatus | None = None
    ) -> list[DocumentRecord]:
        return services(request).documents.list_documents(status)

    @app.get("/documents/{document_id}")
    def get_document(document_id: str, request: Request) -> DocumentRecord:
        """The document with its import status and, for a failed import, the error."""
        return services(request).documents.get(document_id)

    @app.post("/questions")
    def ask_question(body: QuestionRequest, request: Request) -> AnswerResponse:
        """Answer from the selected completed documents, or explain why there is no answer."""
        current = services(request)
        result = current.answerer.answer(
            RetrievalRequest(
                question=body.question,
                document_ids=body.document_ids,
                limit=current.retrieval_limit,
            )
        )
        filenames: dict[str, str] = {}

        def filename_of(document_id: str) -> str:
            if document_id not in filenames:
                filenames[document_id] = current.documents.get(document_id).filename
            return filenames[document_id]

        return AnswerResponse.from_result(result, filename_of)

    @app.get("/evaluation/runs")
    def list_runs(request: Request) -> list[RunOverview]:
        """Stored evaluation runs, newest first, scored with the current assessments."""
        return request.app.state.runs.list_runs()

    @app.get("/evaluation/runs/{run_id}")
    def get_run(run_id: str, request: Request) -> RunRecord:
        """One run record with every case, scored with the current assessments."""
        return request.app.state.runs.get_run(run_id)

    @app.get("/evaluation/runs/{run_id}/cases.csv")
    def get_run_csv(run_id: str, request: Request) -> Response:
        """The run's cases as CSV (UTF-8 with byte order mark, so spreadsheets read umlauts)."""
        record = request.app.state.runs.get_run(run_id)
        return Response(
            "\ufeff" + cases_csv(record),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{run_id}-cases.csv"'},
        )

    return app


def configure_logging() -> None:
    """Show the application's INFO lines (searches, answers, adaptive decisions) on stderr.

    uvicorn configures only its own loggers, so without this the application logs only
    warnings. Only the docugraph logger is set, so library request logs stay quiet.
    """
    package = logging.getLogger("docugraph")
    if any(getattr(handler, "docugraph_api", False) for handler in package.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.docugraph_api = True
    package.addHandler(handler)
    package.setLevel(logging.INFO)


configure_logging()
app = create_app()
