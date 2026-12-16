"""Evaluation command: run the cases of an evaluation set and store a self-describing run record.

    uv run python -m docugraph.evaluation.run [--set evaluation/dev-set.json] [--cases Q01,Q02]

A run uses its own data folder, database and Qdrant collection (`evaluation_settings`), so the
user's documents are never touched; missing evaluation documents are imported first. Each
question is asked against all documents of the set in the case's language. The record
(`runs/<run id>/run.json`) holds the code version, configuration, environment, document
versions, every case's retrieval, answer and timings, and the scores.
"""

import argparse
import logging
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Literal, NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict, Field

from docugraph.answering import SearchPass
from docugraph.config import Settings
from docugraph.errors import ServiceError, ServiceResponseError
from docugraph.evaluation.dataset import EvalCase, EvalSet, Language, Split, load_eval_set
from docugraph.evaluation.imports import ensure_import_configuration
from docugraph.evaluation.retrieval import (
    CaseRetrieval,
    RetrievalSummary,
    index_gaps,
    score_case,
    summarize,
)
from docugraph.evaluation.scoring import (
    Assessments,
    CaseScore,
    ScoreSummary,
    load_assessments,
    score_answer,
    summarize_scores,
)
from docugraph.generation.answer import AnswerFormatError
from docugraph.ingestion.chunking import Chunk
from docugraph.ingestion.documents import ImportStatus, sha256_file
from docugraph.retrieval.dense import RetrievalRequest
from docugraph.services import Components

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[3]
MANUALS_DIR = Path("data/manuals")
RUN_FILE = "run.json"
CASES_FILE = "cases.csv"
# The number of chunks the question API retrieves; evaluated as it is used.
PACKAGES = (
    "docling",
    "docling-core",
    "sentence-transformers",
    "transformers",
    "torch",
    "qdrant-client",
    "httpx",
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DocumentVersion(_Model):
    """An evaluation document as the run used it."""

    eval_id: str
    file: str
    sha256: str
    language: Language
    pages: int
    document_id: str
    imported_at: datetime
    chunks: int


class RetrievedChunk(_Model):
    rank: int
    chunk_id: str
    document: str = Field(description="Evaluation document ID.")
    pages: list[int]
    in_context: bool = Field(description="Given to the model (within the context budget).")
    cited: bool


class CaseRun(_Model):
    case_id: str
    language: Language
    question: str
    expected_answer: str
    answerable: bool
    documents: list[str] = Field(description="Evaluation documents the question searched.")
    seconds: float = Field(description="Wall time of the whole question.")
    error: str | None = None
    status: str | None = None
    gap: str | None = None
    answer: str | None = None
    unknown_citations: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    retrieval_seconds: float | None = None
    # Answer-model time including failed follow-ups; the load, token and
    # truncation fields below describe the final answer only.
    generation_seconds: float | None = None
    load_seconds: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    truncated: bool | None = None
    retrieval: CaseRetrieval | None = None
    score: CaseScore | None = None
    # Completed search passes and the adaptive flow's reasons; retrieval scores use the final
    # pass. Empty in runs before Step 11.
    passes: list[SearchPass] = Field(default_factory=list)
    decisions: list[str] = Field(default_factory=list)


class PipelineConfig(_Model):
    """Everything that changes results; differs between runs only on purpose."""

    retrieval: Literal["dense", "hybrid"] = "dense"
    retrieval_limit: int
    # Chunks each search branch contributes to RRF; None for dense retrieval.
    hybrid_candidates: int | None = None
    # Cross-encoder reranking of the best hits; all None when reranking is off (and in runs
    # before Step 10).
    rerank_model: str | None = None
    rerank_weights_sha256: str | None = None
    rerank_candidates: int | None = None
    rerank_max_tokens: int | None = None
    # One follow-up search after a knowledge gap or unverified answer (Step 11); False in
    # earlier runs.
    adaptive_search: bool = False
    search_scope: Literal["case_language"] = "case_language"
    embedding_model: str
    embedding_dimension: int
    embedding_weights_sha256: str | None
    embedding_passage_prefix: str
    embedding_query_prefix: str
    chunk_max_tokens: int
    context_max_tokens: int
    answer_model: str
    answer_model_digest: str | None
    answer_model_runner: str | None = None  # Ollama's inference engine for the model
    num_ctx: int
    num_predict: int
    temperature: float
    seed: int | None = None  # absent in historical runs, which used no fixed seed
    qdrant_collection: str
    import_config_sha256: str | None = None  # absent in historical runs
    # The answer model was unloaded before the cases, so the run started with an empty prompt
    # cache; False in historical runs, whose answers also depended on the requests before them.
    answer_model_fresh_start: bool = False
    # Unloaded before every case, so no answer depends on earlier cases' requests (such as the
    # adaptive flow's rewrites). Case times then include loading the model. False before Step 11.
    answer_model_fresh_per_case: bool = False


class OllamaInfo(NamedTuple):
    version: str | None = None
    digest: str | None = None
    runner: str | None = None


class Environment(_Model):
    """Software versions; no host names, user names or paths."""

    python: str
    os: str
    packages: dict[str, str | None]
    ollama_version: str | None
    qdrant_version: str | None


class RunRecord(_Model):
    run_id: str
    started_at: datetime
    finished_at: datetime
    split: Split
    eval_set: str
    eval_set_sha256: str
    case_filter: list[str] | None
    git_commit: str | None
    git_dirty: bool | None
    config: PipelineConfig
    environment: Environment
    documents: list[DocumentVersion]
    cases: list[CaseRun]
    errors: list[str] = Field(description="Cases whose model reply was invalid; not scored.")
    retrieval_summary: RetrievalSummary
    score_summary: ScoreSummary
    assessments_file: str
    seconds: float


HELD_OUT_MESSAGE = (
    "The held-out set is reserved for the final evaluation (evaluation/README.md); "
    "pass --allow-held-out only then."
)


class HeldOutError(RuntimeError):
    """The held-out set is reserved for the final evaluation."""


def evaluation_settings(settings: Settings) -> Settings:
    """The same pipeline settings with separate storage, so user documents stay untouched."""
    data_dir = settings.data_dir / "evaluation"
    return settings.model_copy(
        update={
            "data_dir": data_dir,
            "database_url": f"sqlite:///{(data_dir / 'docugraph.sqlite3').as_posix()}",
            "qdrant_collection": f"{settings.qdrant_collection}-evaluation",
        }
    )


def prepare_documents(
    eval_set: EvalSet, manuals_dir: Path, components: Components
) -> list[DocumentVersion]:
    """Find each evaluation document by content hash; import it if it is not completed yet."""
    components.importer.recover_interrupted()
    versions = []
    for document in eval_set.documents:
        path = manuals_dir / document.file
        if not path.is_file():
            raise FileNotFoundError(
                f"Evaluation document missing: {path} (see docs/test-documents.md)"
            )
        if sha256_file(path) != document.sha256:
            raise ValueError(f"{path} is not the version of the evaluation set (SHA-256 differs)")
        record = components.documents.find_by_hash(document.sha256)
        if record is None or record.status is not ImportStatus.COMPLETED:
            logger.info("Importing %s", document.file)
            record = components.importer.import_file(path).document
            record = components.documents.get(record.id)
        if record.status is not ImportStatus.COMPLETED:
            raise RuntimeError(f"Import of {document.file} failed: {record.error_message}")
        versions.append(
            DocumentVersion(
                eval_id=document.id,
                file=document.file,
                sha256=document.sha256,
                language=document.language,
                pages=document.pages,
                document_id=record.id,
                imported_at=record.updated_at,
                chunks=components.index.count(record.id),
            )
        )
    return versions


def run_cases(
    eval_set: EvalSet,
    documents: Sequence[DocumentVersion],
    components: Components,
    assessments: Assessments,
    limit: int,
    before_case: Callable[[], None] | None = None,
) -> list[CaseRun]:
    ids = {version.eval_id: version.document_id for version in documents}
    eval_ids = {version.document_id: version.eval_id for version in documents}
    indexed = {v.document_id: components.index.chunks(v.document_id) for v in documents}
    chunks_by_id = {chunk.id: chunk for chunks in indexed.values() for chunk in chunks}
    all_chunks = [chunk for chunks in indexed.values() for chunk in chunks]
    runs = []
    for case in eval_set.cases:
        scope = [v.eval_id for v in documents if v.language == case.language]
        logger.info("Case %s", case.id)
        if before_case is not None:
            before_case()
        started = time.perf_counter()
        try:
            result = components.answerer.answer(
                RetrievalRequest(
                    question=case.question,
                    document_ids=[ids[eval_id] for eval_id in scope],
                    limit=limit,
                )
            )
        except AnswerFormatError as error:
            runs.append(
                CaseRun(
                    case_id=case.id,
                    language=case.language,
                    question=case.question,
                    expected_answer=case.expected_answer,
                    answerable=case.answerable,
                    documents=scope,
                    seconds=time.perf_counter() - started,
                    error=str(error),
                )
            )
            continue
        seconds = time.perf_counter() - started
        retrieved = [chunks_by_id[chunk_id] for chunk_id in result.retrieved_chunk_ids]
        generation = result.generation
        given = {s.chunk.id for s in generation.sources} if generation else set()
        cited = {c.chunk.id for c in result.citations}
        gaps = index_gaps(case, all_chunks, ids) if case.answerable else []
        runs.append(
            CaseRun(
                case_id=case.id,
                language=case.language,
                question=case.question,
                expected_answer=case.expected_answer,
                answerable=case.answerable,
                documents=scope,
                seconds=seconds,
                status=result.status,
                gap=result.gap,
                answer=result.text,
                unknown_citations=result.unknown_citations,
                retrieved=[
                    RetrievedChunk(
                        rank=rank,
                        chunk_id=chunk.id,
                        document=eval_ids[chunk.document_id],
                        pages=chunk.pages,
                        in_context=chunk.id in given,
                        cited=chunk.id in cited,
                    )
                    for rank, chunk in enumerate(retrieved, start=1)
                ],
                retrieval_seconds=result.retrieval_seconds,
                generation_seconds=result.model_seconds,
                load_seconds=generation.load_seconds if generation else None,
                prompt_tokens=generation.prompt_tokens if generation else None,
                output_tokens=generation.output_tokens if generation else None,
                truncated=generation.truncated if generation else None,
                retrieval=_retrieval(case, retrieved, ids, gaps),
                score=score_answer(case, result, ids, assessments, extraction_gap=bool(gaps)),
                passes=result.passes,
                decisions=result.decisions,
            )
        )
    return runs


def _retrieval(
    case: EvalCase, retrieved: list[Chunk], ids: dict[str, str], gaps: list[int]
) -> CaseRetrieval | None:
    return score_case(case, retrieved, ids, gaps) if case.answerable else None


def pipeline_config(
    settings: Settings,
    components: Components,
    model: OllamaInfo,
    import_config_sha256: str | None = None,
    answer_model_fresh_start: bool = False,
    answer_model_fresh_per_case: bool = False,
) -> PipelineConfig:
    embedding = components.embedder.config
    hybrid = settings.retrieval_mode == "hybrid"
    rerank = settings.rerank
    return PipelineConfig(
        retrieval=settings.retrieval_mode,
        retrieval_limit=settings.retrieval_limit,
        hybrid_candidates=settings.hybrid_candidates if hybrid else None,
        rerank_model=settings.reranker_model_path.name if rerank else None,
        rerank_weights_sha256=weights_sha256(settings.reranker_model_path) if rerank else None,
        rerank_candidates=settings.rerank_candidates if rerank else None,
        rerank_max_tokens=settings.rerank_max_tokens if rerank else None,
        adaptive_search=settings.adaptive_search,
        embedding_model=embedding.model,
        embedding_dimension=embedding.dimension,
        embedding_weights_sha256=weights_sha256(settings.embedding_model_path),
        embedding_passage_prefix=embedding.passage_prefix,
        embedding_query_prefix=settings.embedding_query_prefix,
        chunk_max_tokens=settings.chunk_max_tokens,
        context_max_tokens=settings.context_max_tokens,
        answer_model=settings.ollama_model,
        answer_model_digest=model.digest,
        answer_model_runner=model.runner,
        num_ctx=settings.ollama_num_ctx,
        num_predict=settings.ollama_num_predict,
        temperature=settings.ollama_temperature,
        seed=settings.ollama_seed,
        qdrant_collection=settings.qdrant_collection,
        import_config_sha256=import_config_sha256,
        answer_model_fresh_start=answer_model_fresh_start,
        answer_model_fresh_per_case=answer_model_fresh_per_case,
    )


def weights_sha256(model_path: Path) -> str | None:
    """Fingerprint of a model's weights file, which identifies its revision."""
    for name in ("model.safetensors", "pytorch_model.bin"):
        if (model_path / name).is_file():
            return sha256_file(model_path / name)
    return None


def ollama_info(client: httpx.Client, model: str) -> OllamaInfo:
    """Ollama version, digest and runner of the answer model; None where Ollama does not say.

    The loaded model (/api/ps) is the one that answered, so it is preferred. Ollama can list
    several models under one name (for example after converting a model for another runner);
    the installed list (/api/tags) is used only when it names exactly one.
    """
    try:
        version = client.get("/api/version").raise_for_status().json().get("version")
        loaded = client.get("/api/ps").raise_for_status().json().get("models", [])
        names = {model, f"{model}:latest"}
        running = [m for m in loaded if m.get("name") in names]
        if running:
            return OllamaInfo(version, running[0].get("digest"), running[0].get("runner"))
        tags = client.get("/api/tags").raise_for_status().json().get("models", [])
    except (httpx.HTTPError, ValueError, AttributeError):
        return OllamaInfo()
    installed = [m for m in tags if m.get("name") in names]
    if len(installed) != 1:
        return OllamaInfo(version)
    details = installed[0].get("details") or {}
    return OllamaInfo(version, installed[0].get("digest"), details.get("runner"))


def unload_answer_model(client: httpx.Client, model: str, timeout_seconds: float = 30.0) -> None:
    """Unload the answer model and wait until Ollama no longer lists it as loaded.

    llama-server reuses the computed state of earlier prompts that share a prefix, which changed
    up to 21 of 44 answers depending on the requests before a run (Step 9, 2026-10-13). A run
    that starts with a freshly loaded model gives the same answers every time.
    """
    names = {model, f"{model}:latest"}
    try:
        client.post("/api/generate", json={"model": model, "keep_alive": 0}).raise_for_status()
        deadline = time.monotonic() + timeout_seconds
        while True:
            loaded = client.get("/api/ps").raise_for_status().json().get("models", [])
            if not any(m.get("name") in names for m in loaded):
                return
            if time.monotonic() > deadline:
                break
            time.sleep(0.5)
    except (httpx.HTTPError, ValueError, AttributeError) as error:
        raise ServiceResponseError(
            "Ollama", f"Could not unload {model} before the run: {error}"
        ) from error
    raise ServiceResponseError(
        "Ollama", f"{model} was still loaded {timeout_seconds:.0f} s after the unload request"
    )


def environment(ollama_version: str | None, qdrant_version: str | None) -> Environment:
    def version(package: str) -> str | None:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return None

    return Environment(
        python=platform.python_version(),
        os=f"{platform.system()} {platform.release()}",
        packages={package: version(package) for package in PACKAGES},
        ollama_version=ollama_version,
        qdrant_version=qdrant_version,
    )


def git_state(root: Path = ROOT) -> tuple[str | None, bool | None]:
    """Commit and whether tracked files differ from it; None outside a Git checkout."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        changes = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(changes.strip())


def default_assessments_path(set_path: Path) -> Path:
    return set_path.with_name(f"{set_path.stem}-assessments.json")


def write_run(record: RunRecord, runs_dir: Path) -> Path:
    """Write run.json and, for spreadsheets, cases.csv into the run's folder."""
    from docugraph.evaluation.results import cases_csv

    path = runs_dir / record.run_id / RUN_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    (path.parent / CASES_FILE).write_text(cases_csv(record), encoding="utf-8-sig", newline="")
    return path


def evaluate(
    set_path: Path,
    settings: Settings,
    components: Components,
    manuals_dir: Path = MANUALS_DIR,
    assessments_path: Path | None = None,
    case_ids: Sequence[str] | None = None,
    allow_held_out: bool = False,
    environment_info: Environment | None = None,
    answer_model: Callable[[], OllamaInfo] | None = None,
    unload_model: Callable[[], None] | None = None,
    fresh_model_per_case: bool = False,
) -> RunRecord:
    """Run the cases; `answer_model` describes the answer model and is called after the cases,
    while the model that answered is still loaded. `unload_model` is called after the imports and
    before the first case, so that the answers do not depend on earlier requests; with
    `fresh_model_per_case` also before every case, so they do not depend on earlier cases."""
    started_at = datetime.now(UTC)
    started = time.perf_counter()
    eval_set = load_eval_set(set_path)
    dataset_sha256 = sha256_file(set_path)
    if eval_set.split == "held-out" and not allow_held_out:
        raise HeldOutError(HELD_OUT_MESSAGE)
    if case_ids is not None:
        unknown = set(case_ids) - {case.id for case in eval_set.cases}
        if unknown:
            raise ValueError(f"Unknown case IDs: {', '.join(sorted(unknown))}")
        eval_set = eval_set.model_copy(
            update={"cases": [case for case in eval_set.cases if case.id in set(case_ids)]}
        )
    assessments_path = assessments_path or default_assessments_path(set_path)
    assessments = load_assessments(assessments_path, dataset_sha256)
    import_config_sha256 = ensure_import_configuration(settings, components)
    documents = prepare_documents(eval_set, manuals_dir, components)
    if unload_model is not None:
        unload_model()
    if fresh_model_per_case and unload_model is None:
        raise ValueError("A fresh model per case needs a way to unload the model")
    cases = run_cases(
        eval_set,
        documents,
        components,
        assessments,
        settings.retrieval_limit,
        unload_model if fresh_model_per_case else None,
    )
    environment_info = environment_info or environment(None, None)
    model = OllamaInfo()
    if answer_model is not None:
        model = answer_model()
        environment_info = environment_info.model_copy(update={"ollama_version": model.version})
    commit, dirty = git_state()
    finished_at = datetime.now(UTC)
    return RunRecord(
        run_id=f"{started_at:%Y%m%dT%H%M%SZ}-{eval_set.split}",
        started_at=started_at,
        finished_at=finished_at,
        split=eval_set.split,
        eval_set=set_path.as_posix(),
        eval_set_sha256=dataset_sha256,
        case_filter=sorted(case_ids) if case_ids is not None else None,
        git_commit=commit,
        git_dirty=dirty,
        config=pipeline_config(
            settings,
            components,
            model,
            import_config_sha256,
            unload_model is not None,
            fresh_model_per_case,
        ),
        environment=environment_info,
        documents=documents,
        cases=cases,
        errors=[run.case_id for run in cases if run.error],
        retrieval_summary=summarize(run.retrieval for run in cases if run.retrieval),
        score_summary=summarize_scores(run.score for run in cases if run.score),
        assessments_file=assessments_path.as_posix(),
        seconds=time.perf_counter() - started,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=Path("evaluation/dev-set.json"))
    parser.add_argument("--cases", help="Comma-separated case IDs; default: all cases.")
    parser.add_argument("--assessments", type=Path, help="Default: <set>-assessments.json.")
    parser.add_argument("--manuals", type=Path, default=MANUALS_DIR)
    parser.add_argument("--runs", type=Path, help="Default: DOCUGRAPH_RUNS_DIR (runs).")
    parser.add_argument("--allow-held-out", action="store_true")
    parser.add_argument(
        "--fresh-model-per-case",
        action="store_true",
        help="Unload the answer model before every case, so no answer depends on earlier cases.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from docugraph.services import build_components
    from docugraph.startup_check import StartupCheckError

    settings = evaluation_settings(Settings())
    case_ids = args.cases.split(",") if args.cases else None
    if load_eval_set(args.set).split == "held-out" and not args.allow_held_out:
        print(f"Evaluation not run: {HELD_OUT_MESSAGE}", file=sys.stderr)
        return 1
    try:
        with (
            build_components(settings) as components,
            httpx.Client(base_url=settings.ollama_url, timeout=10) as client,
        ):
            qdrant_version = components.qdrant.info().version
            record = evaluate(
                args.set,
                settings,
                components,
                args.manuals,
                args.assessments,
                case_ids,
                args.allow_held_out,
                environment(None, qdrant_version),
                lambda: ollama_info(client, settings.ollama_model),
                lambda: unload_answer_model(client, settings.ollama_model),
                args.fresh_model_per_case,
            )
    except (StartupCheckError, HeldOutError, ServiceError, FileNotFoundError, ValueError) as error:
        print(f"Evaluation not run: {error}", file=sys.stderr)
        return 1
    path = write_run(record, args.runs or settings.runs_dir)
    print(summary_text(record))
    print(f"Run record: {path}")
    return 0


def summary_text(record: RunRecord) -> str:
    retrieval, scores = record.retrieval_summary, record.score_summary

    def pct(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    lines = [
        f"Run {record.run_id}: {len(record.cases)} cases in {record.seconds:.0f} s",
        f"Retrieval ({retrieval.cases} answerable cases, "
        f"extraction gaps: {', '.join(retrieval.extraction_gaps) or 'none'}): "
        + ", ".join(f"recall@{k} {pct(v)}" for k, v in retrieval.recall_at.items())
        + f", MRR {retrieval.mrr:.2f}",
        f"Answers: correct {pct(scores.correct_rate)}, "
        f"correct refusals {pct(scores.correct_refusal_rate)}, "
        f"false refusals {pct(scores.false_refusal_rate)}, "
        f"complete source support {pct(scores.complete_support_rate)}",
        "Outcomes: " + ", ".join(f"{o} {n}" for o, n in scores.outcomes.items() if n),
        f"Assessments: {scores.manual_assessments} manual, "
        f"{scores.model_based_assessments} model-based",
    ]
    if record.errors:
        lines.append(f"Invalid model replies (not scored): {', '.join(record.errors)}")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
