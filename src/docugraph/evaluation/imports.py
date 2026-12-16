"""Reject evaluation caches whose extraction, chunking or embedding inputs have changed."""

import hashlib
import json
from importlib import metadata
from pathlib import Path

from docugraph.config import Settings
from docugraph.ingestion.documents import sha256_file
from docugraph.services import Components

MANIFEST = "import-config.json"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
IMPORT_CODE = ("ingestion/extraction.py", "ingestion/chunking.py", "embeddings.py", "keywords.py")
IMPORT_PACKAGES = ("docling", "docling-core", "sentence-transformers", "transformers", "torch")
FRESH_STORAGE = (
    "Use fresh DOCUGRAPH_DATA_DIR and DOCUGRAPH_QDRANT_COLLECTION values together, then run "
    "the evaluation again. Existing imports are preserved; see docs/evaluation.md."
)


def _model_files(folder: Path) -> dict[str, str]:
    """Hash local model inputs, excluding download bookkeeping and documentation."""
    return {
        path.relative_to(folder).as_posix(): sha256_file(path)
        for path in sorted(folder.rglob("*"))
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(folder).parts)
        and path.suffix.lower() not in {".md", ".log"}
    }


def import_configuration(settings: Settings, components: Components) -> dict:
    """Inputs that produced indexed chunks; answer and query settings do not affect imports."""
    return {
        # 2: every chunk also has a keyword vector (Step 9); version 1 storage has none.
        "version": 2,
        "chunk_max_tokens": settings.chunk_max_tokens,
        "embedding": components.embedder.config.model_dump(),
        "keywords": components.index.keywords.model_dump(),
        "embedding_files": _model_files(settings.embedding_model_path),
        "docling_files": _model_files(settings.docling_models_path),
        "packages": {name: metadata.version(name) for name in IMPORT_PACKAGES},
        "code": {name: sha256_file(PACKAGE_ROOT / name) for name in IMPORT_CODE},
        "qdrant_collection": settings.qdrant_collection,
    }


def ensure_import_configuration(settings: Settings, components: Components) -> str:
    """Check before recovery/import; never certify existing data with unknown provenance.

    The manifest is written before a first import so interrupted imports and their retained
    extractions are also protected. Evaluation uses one importing process at a time.
    """
    current = import_configuration(settings, components)
    serialized = json.dumps(current, sort_keys=True, separators=(",", ":"))
    path = settings.data_dir / MANIFEST
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != current:
            raise ValueError(f"Evaluation import configuration changed. {FRESH_STORAGE}")
    else:
        if components.documents.list_documents() or components.index.count():
            raise ValueError(f"Evaluation imports have no configuration manifest. {FRESH_STORAGE}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(path)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()
