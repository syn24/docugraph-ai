"""The evaluation command: document preparation, case runs and the stored run record."""

import hashlib
import json
import logging
import shutil

import httpx
import pytest
from helpers import evaluation_setup, run_eval

from docugraph.config import Settings
from docugraph.errors import ServiceResponseError
from docugraph.evaluation import run
from docugraph.evaluation.run import (
    HeldOutError,
    OllamaInfo,
    RunRecord,
    evaluation_settings,
    git_state,
    ollama_info,
    summary_text,
    unload_answer_model,
    write_run,
)
from docugraph.evaluation.scoring import Outcome
from docugraph.retrieval.hybrid import DEFAULT_CANDIDATES


@pytest.fixture
def setup(tmp_path):
    current = evaluation_setup(tmp_path)
    yield current
    current["close"]()


def test_run_imports_documents_and_records_their_versions(setup):
    record = run_eval(setup)

    assert [d.eval_id for d in record.documents] == ["manual-en", "manual-de"]
    assert all(d.chunks == 1 for d in record.documents)
    assert setup["extractor"].calls == 2
    assert record.split == "development"
    assert record.eval_set_sha256 == hashlib.sha256(setup["set"].read_bytes()).hexdigest()


def test_second_run_reuses_the_imported_documents(setup):
    first = run_eval(setup)
    second = run_eval(setup)

    assert setup["extractor"].calls == 2
    assert [d.document_id for d in second.documents] == [d.document_id for d in first.documents]
    assert first.config.import_config_sha256 == second.config.import_config_sha256
    assert len(first.config.import_config_sha256) == 64


def test_changed_chunk_budget_is_rejected_before_reusing_imports(setup, monkeypatch):
    first = run_eval(setup)
    before = setup["components"].index.chunks(first.documents[0].document_id)
    setup["settings"] = setup["settings"].model_copy(update={"chunk_max_tokens": 20})
    monkeypatch.setattr(setup["components"].importer, "recover_interrupted", pytest.fail)
    setup["ollama"].requests.clear()
    with pytest.raises(ValueError, match="configuration changed.*DOCUGRAPH_DATA_DIR"):
        run_eval(setup)
    assert setup["components"].index.chunks(first.documents[0].document_id) == before
    assert not setup["ollama"].requests


def test_cached_imports_without_manifest_are_not_certified_retroactively(setup):
    from docugraph.evaluation.imports import MANIFEST

    first = run_eval(setup)
    path = setup["settings"].data_dir / MANIFEST
    path.unlink()
    with pytest.raises(ValueError, match="no configuration manifest"):
        run_eval(setup)
    assert not path.exists()
    assert setup["components"].index.count() == sum(d.chunks for d in first.documents)


@pytest.mark.parametrize(
    "folder, filename",
    [
        ("embedding_model_path", "model.safetensors"),
        ("embedding_model_path", "tokenizer.json"),
        ("docling_models_path", "model.safetensors"),
    ],
)
def test_changed_model_inputs_are_rejected_even_under_the_same_name(setup, folder, filename):
    path = getattr(setup["settings"], folder) / filename
    path.parent.mkdir()
    path.write_bytes(b"original input")
    run_eval(setup)
    path.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="configuration changed"):
        run_eval(setup)


def test_changed_keyword_vectors_are_rejected(setup):
    from docugraph.keywords import KeywordConfig

    first = run_eval(setup)
    setup["components"].index.keywords = KeywordConfig(tokenizer_version=2)
    with pytest.raises(ValueError, match="configuration changed"):
        run_eval(setup)
    assert first.config.import_config_sha256


def test_keyword_code_change_rejects_cached_imports_before_recovery(setup, tmp_path, monkeypatch):
    from docugraph.evaluation import imports

    code_root = tmp_path / "import-code"
    for name in {*imports.IMPORT_CODE, "keywords.py"}:
        target = code_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(imports.PACKAGE_ROOT / name, target)
    monkeypatch.setattr(imports, "PACKAGE_ROOT", code_root)
    run_eval(setup)
    keyword_code = code_root / "keywords.py"
    keyword_code.write_text(
        keyword_code.read_text(encoding="utf-8") + "\n# Changed implementation.\n", encoding="utf-8"
    )
    monkeypatch.setattr(setup["components"].importer, "recover_interrupted", pytest.fail)
    setup["ollama"].requests.clear()

    with pytest.raises(ValueError, match="configuration changed"):
        run_eval(setup)
    assert not setup["ollama"].requests


def test_query_and_answer_changes_can_reuse_imports(setup):
    first = run_eval(setup)
    setup["settings"] = setup["settings"].model_copy(
        update={
            "embedding_query_prefix": "new query: ",
            "ollama_temperature": 0.2,
            "context_max_tokens": 200,
        }
    )
    second = run_eval(setup)
    assert second.config.import_config_sha256 == first.config.import_config_sha256
    assert setup["extractor"].calls == 2


def test_each_question_searches_the_documents_of_its_language(setup):
    cases = {case.case_id: case for case in run_eval(setup).cases}

    assert cases["X01"].documents == ["manual-en"]
    assert cases["X01-DE"].documents == ["manual-de"]
    assert [r.document for r in cases["X01-DE"].retrieved] == ["manual-de"]


def test_case_records_retrieval_answer_timings_and_scores(setup):
    case = next(c for c in run_eval(setup).cases if c.case_id == "X01")

    assert case.status == "answered" and case.answer == "The cable is blue."
    assert [(r.rank, r.pages, r.in_context, r.cited) for r in case.retrieved] == [
        (1, [2], True, True)
    ]
    assert case.retrieval.group_ranks == [1]
    assert case.score.support == "complete"
    assert case.score.outcome is Outcome.PENDING
    assert case.prompt_tokens == 300 and case.load_seconds == 2.5
    assert case.seconds >= case.retrieval_seconds >= 0


def test_unanswerable_cases_are_scored_on_the_answer_only(setup):
    record = run_eval(setup)
    unanswerable = next(c for c in record.cases if c.case_id == "X02")

    assert unanswerable.retrieval is None
    assert unanswerable.score.outcome is Outcome.ANSWERED_UNANSWERABLE
    assert record.retrieval_summary.cases == 2
    assert record.score_summary.outcomes[Outcome.ANSWERED_UNANSWERABLE] == 1


def test_assessments_file_is_used_for_verdicts(setup):
    assessment = {"case_id": "X01", "answer": "The cable is blue.", "verdict": "correct"}
    assessment["dataset_sha256"] = hashlib.sha256(setup["set"].read_bytes()).hexdigest()
    path = setup["tmp"] / "assessments.json"
    path.write_text(json.dumps([{**assessment, "assessor": "author"}]), encoding="utf-8")

    record = run_eval(setup)

    assert next(c for c in record.cases if c.case_id == "X01").score.outcome is Outcome.CORRECT
    assert record.score_summary.manual_assessments == 1
    assert record.assessments_file == path.as_posix()


def test_invalid_model_reply_is_recorded_and_not_scored(setup):
    setup["ollama"].response["message"]["content"] = "not json"

    record = run_eval(setup, case_ids=["X01"])

    assert record.errors == ["X01"]
    assert record.cases[0].error and record.cases[0].score is None
    assert record.score_summary.cases == 0


def test_case_filter_runs_only_the_named_cases(setup):
    record = run_eval(setup, case_ids=["X01-DE"])
    assert [c.case_id for c in record.cases] == ["X01-DE"]
    assert record.case_filter == ["X01-DE"]
    with pytest.raises(ValueError, match="Unknown case IDs: X99"):
        run_eval(setup, case_ids=["X99"])


def test_held_out_set_needs_explicit_permission(setup):
    data = json.loads(setup["set"].read_text(encoding="utf-8"))
    setup["set"].write_text(json.dumps({**data, "split": "held-out"}), encoding="utf-8")

    with pytest.raises(HeldOutError, match="reserved for the final evaluation"):
        run_eval(setup)
    assert setup["extractor"].calls == 0
    assert run_eval(setup, allow_held_out=True).split == "held-out"


def test_command_refuses_the_held_out_set_before_starting_services(setup, capsys, monkeypatch):
    data = json.loads(setup["set"].read_text(encoding="utf-8"))
    setup["set"].write_text(json.dumps({**data, "split": "held-out"}), encoding="utf-8")
    monkeypatch.setattr("docugraph.services.build_components", pytest.fail)

    assert run.main(["--set", str(setup["set"])]) == 1
    assert "reserved for the final evaluation" in capsys.readouterr().err


def test_document_with_another_version_is_refused(setup):
    (setup["manuals"] / "manual-de.pdf").write_bytes(b"%PDF-1.4 changed")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        run_eval(setup)
    (setup["manuals"] / "manual-de.pdf").unlink()
    with pytest.raises(FileNotFoundError, match="manual-de.pdf"):
        run_eval(setup)


def test_record_holds_configuration_and_round_trips_through_json(setup):
    asked_before = []

    def answer_model():
        asked_before.append(len(setup["ollama"].requests))
        return OllamaInfo("0.40.1", "sha256:abc", "llamacpp")

    record = run_eval(setup, answer_model=answer_model)

    assert asked_before == [3]  # described after every case was asked, while still loaded
    assert record.config.retrieval == "dense"
    assert record.config.retrieval_limit == 5
    assert record.config.hybrid_candidates is None
    assert record.config.answer_model_fresh_start is False
    assert record.config.embedding_model == "test-model"
    assert record.config.answer_model_digest == "sha256:abc"
    assert record.config.answer_model_runner == "llamacpp"
    assert record.environment.ollama_version == "0.40.1"
    assert record.config.num_ctx == setup["settings"].ollama_num_ctx
    assert record.config.seed == setup["settings"].ollama_seed == 42
    assert record.config.embedding_weights_sha256 is None  # no weights file in the test
    assert record.environment.packages["docling"]
    path = write_run(record, setup["tmp"] / "runs")
    assert path.name == "run.json" and path.parent.name == record.run_id
    assert RunRecord.model_validate_json(path.read_text(encoding="utf-8")) == record


def test_hybrid_run_searches_and_records_hybrid_retrieval(tmp_path, caplog):
    setup = evaluation_setup(tmp_path, retrieval_mode="hybrid")
    try:
        with caplog.at_level(logging.INFO, logger="docugraph.retrieval.dense"):
            record = run_eval(setup)
    finally:
        setup["close"]()

    assert record.config.retrieval == "hybrid"
    assert record.config.hybrid_candidates == DEFAULT_CANDIDATES
    assert caplog.text.count("Hybrid retrieval") == len(record.cases)
    assert "Dense retrieval" not in caplog.text


def test_summary_text_names_metrics_and_assessment_kinds(setup):
    text = summary_text(run_eval(setup))
    assert "recall@1 100%" in text and "MRR 1.00" in text
    assert "answered_unanswerable 1" in text
    assert "0 manual, 0 model-based" in text


def test_evaluation_uses_separate_storage():
    settings = evaluation_settings(Settings(_env_file=None))
    assert settings.data_dir.as_posix() == "data/evaluation"
    assert settings.database_url == "sqlite:///data/evaluation/docugraph.sqlite3"
    assert settings.qdrant_collection == "chunks-evaluation"
    assert settings.ollama_model == Settings(_env_file=None).ollama_model


def ollama_client(loaded, installed, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        if status != 200:
            return httpx.Response(status)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.1"})
        models = loaded if request.url.path == "/api/ps" else installed
        return httpx.Response(200, json={"models": models})

    return httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))


def test_ollama_info_prefers_the_loaded_model():
    # After a conversion Ollama lists two models under one name; the loaded one answered.
    installed = [
        {"name": "m:latest", "digest": "converted-source", "details": {"runner": "ggml"}},
        {"name": "m:latest", "digest": "converted", "details": {"runner": "llamacpp"}},
    ]
    loaded = [{"name": "m:latest", "digest": "converted", "runner": "llamacpp"}]
    client = ollama_client(loaded, installed)
    assert ollama_info(client, "m") == OllamaInfo("0.40.1", "converted", "llamacpp")
    # Not loaded: two installed candidates are not guessed between.
    assert ollama_info(ollama_client([], installed), "m") == OllamaInfo("0.40.1")


def test_ollama_info_falls_back_to_a_single_installed_model():
    installed = [{"name": "m:latest", "digest": "abc", "details": {"runner": "ggml"}}]
    client = ollama_client([{"name": "other", "digest": "x"}], installed)
    assert ollama_info(client, "m") == OllamaInfo("0.40.1", "abc", "ggml")
    assert ollama_info(client, "missing") == OllamaInfo("0.40.1")
    assert ollama_info(ollama_client([], [], status=500), "m") == OllamaInfo()


def test_answer_model_is_unloaded_after_the_imports_and_before_the_first_case(setup):
    seen = []

    def unload_model():
        seen.append((setup["extractor"].calls, len(setup["ollama"].requests)))

    record = run_eval(setup, unload_model=unload_model)

    assert seen == [(2, 0)]  # both manuals imported, no question asked yet
    assert len(setup["ollama"].requests) == 3
    assert record.config.answer_model_fresh_start is True
    assert record.config.answer_model_fresh_per_case is False


def test_fresh_model_per_case_unloads_before_every_case(setup):
    seen = []

    def unload_model():
        seen.append(len(setup["ollama"].requests))

    record = run_eval(setup, unload_model=unload_model, fresh_model_per_case=True)

    # Once before the cases, then before each case: no case sees an earlier case's requests.
    assert seen == [0, 0, 1, 2]
    assert record.config.answer_model_fresh_per_case is True
    with pytest.raises(ValueError, match="needs a way to unload"):
        run_eval(setup, fresh_model_per_case=True)


def unload_client(still_loaded_polls, status=200):
    """Fake Ollama that keeps the model loaded for a number of /api/ps polls after unloading."""
    requests = []

    def handler(request):
        requests.append((request.url.path, request.content))
        if request.url.path == "/api/generate":
            return httpx.Response(status, json={"done_reason": "unload"})
        polls = sum(path == "/api/ps" for path, _ in requests)
        models = [{"name": "m:latest"}] if polls <= still_loaded_polls else [{"name": "other"}]
        return httpx.Response(200, json={"models": models})

    client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return client, requests


def test_unload_answer_model_waits_until_ollama_has_unloaded_it(monkeypatch):
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    client, requests = unload_client(still_loaded_polls=2)

    unload_answer_model(client, "m")

    assert requests[0][0] == "/api/generate"
    assert json.loads(requests[0][1]) == {"model": "m", "keep_alive": 0}
    assert [path for path, _ in requests[1:]] == ["/api/ps"] * 3


@pytest.mark.parametrize(("still_loaded_polls", "status"), [(1000, 200), (0, 500)])
def test_unload_failures_stop_the_run(monkeypatch, still_loaded_polls, status):
    monkeypatch.setattr(run.time, "sleep", lambda seconds: None)
    client, _ = unload_client(still_loaded_polls, status)

    with pytest.raises(ServiceResponseError, match="m"):
        unload_answer_model(client, "m", timeout_seconds=0)


def test_git_state_outside_a_checkout_is_unknown(tmp_path):
    commit, dirty = git_state()
    assert commit is None or len(commit) == 40
    assert git_state(tmp_path) == (None, None)
