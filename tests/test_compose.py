import json
import re
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest
import yaml

from docugraph.config import Settings

COMPOSE_FILE = Path(__file__).resolve().parents[1] / "compose.yaml"
PORT_MAPPING = re.compile(r"^127\.0\.0\.1:\$\{QDRANT_HOST_PORT:-(\d+)\}:6333$")


@pytest.fixture(scope="module")
def compose() -> dict:
    return yaml.safe_load(COMPOSE_FILE.read_text("utf-8"))


def test_published_ports_bind_to_localhost_only(compose):
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), f"{name} publishes {port} beyond localhost"


def test_qdrant_image_is_pinned(compose):
    image = compose["services"]["qdrant"]["image"]

    assert re.fullmatch(r"qdrant/qdrant:v\d+\.\d+\.\d+", image)


def test_qdrant_storage_uses_named_volume(compose):
    volumes = compose["services"]["qdrant"]["volumes"]

    assert "qdrant_storage:/qdrant/storage" in volumes
    assert "qdrant_storage" in compose["volumes"]


def test_default_host_port_matches_default_qdrant_url(compose, monkeypatch):
    monkeypatch.delenv("DOCUGRAPH_QDRANT_URL", raising=False)
    (mapping,) = compose["services"]["qdrant"]["ports"]
    default_port = int(PORT_MAPPING.fullmatch(mapping).group(1))

    url = urlsplit(Settings(_env_file=None).qdrant_url)

    assert (url.hostname, url.port) == ("127.0.0.1", default_port)


@pytest.mark.integration
def test_qdrant_service_is_ready_and_matches_pinned_version(compose):
    base = Settings().qdrant_url.rstrip("/")
    pinned = compose["services"]["qdrant"]["image"].rsplit(":v", 1)[1]

    with urllib.request.urlopen(f"{base}/readyz", timeout=5) as response:
        assert response.status == 200
    with urllib.request.urlopen(f"{base}/", timeout=5) as response:
        assert json.load(response)["version"] == pinned
