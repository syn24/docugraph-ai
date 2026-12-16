import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from docugraph.config import Settings
from docugraph.retrieval.dense import RetrievalRequest
from docugraph.retrieval.hybrid import DEFAULT_CANDIDATES

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"


def test_defaults_without_env_file(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(f"DOCUGRAPH_{name.upper()}", raising=False)

    settings = Settings(_env_file=None)

    assert settings.data_dir == Path("data")
    assert settings.qdrant_url == "http://127.0.0.1:6333"
    assert settings.ollama_url == "http://localhost:11434"
    assert settings.retrieval_mode == "hybrid"


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("DOCUGRAPH_QDRANT_URL", "http://qdrant:6333")

    assert Settings(_env_file=None).qdrant_url == "http://qdrant:6333"


def test_retrieval_mode_accepts_only_dense_or_hybrid(monkeypatch):
    monkeypatch.setenv("DOCUGRAPH_RETRIEVAL_MODE", "dense")
    assert Settings(_env_file=None).retrieval_mode == "dense"

    monkeypatch.setenv("DOCUGRAPH_RETRIEVAL_MODE", "sparse")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_env_example_documents_exactly_the_settings_fields():
    documented = set(re.findall(r"^DOCUGRAPH_(\w+)=", ENV_EXAMPLE.read_text("utf-8"), re.M))

    assert documented == {name.upper() for name in Settings.model_fields}


def test_search_size_and_reranking_defaults(monkeypatch):
    for name in Settings.model_fields:
        monkeypatch.delenv(f"DOCUGRAPH_{name.upper()}", raising=False)

    settings = Settings(_env_file=None)

    assert settings.retrieval_limit == RetrievalRequest.model_fields["limit"].default == 5
    assert settings.hybrid_candidates == DEFAULT_CANDIDATES == 20
    assert settings.rerank is True
    assert (settings.rerank_candidates, settings.rerank_max_tokens) == (10, 512)
    assert settings.reranker_model_path == Path("models/rerankers/mmarco-mMiniLMv2-L12-H384-v1")


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("retrieval_limit", 0),
        ("retrieval_limit", 101),
        ("hybrid_candidates", 0),
        ("rerank_candidates", 0),
        ("rerank_max_tokens", 513),
    ],
)
def test_search_sizes_outside_their_range_are_rejected(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})
