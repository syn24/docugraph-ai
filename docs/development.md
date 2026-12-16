# Development

## Tests and Linting

```powershell
uv sync                  # create .venv and install dependencies from uv.lock
uv run pytest            # run CPU-only tests
uv run ruff check .      # lint
uv run ruff format .     # format
```

Tests that need real models, a GPU or local services are marked `integration` and are skipped
by default; run them with `uv run pytest -m integration`. Browser tests of the Streamlit page are
marked `gui`; run them with `uv run pytest -m gui`. They use an installed Chrome, or a browser
installed with `uv run playwright install chromium`, and skip when neither is available.

### Continuous Integration

The GitHub Actions workflow [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) runs
`uv sync --locked`, Ruff lint, the Ruff format check and the CPU tests on a fresh machine without
models, GPU, Qdrant, Ollama or test PDFs. It runs on Linux for every push and pull request, and
additionally on Windows for pushes to `main`. The `integration` and `gui` tests stay local. The
actions are pinned to commit SHAs; update the SHA and the version comment together.

## In VS Code

Open the project folder and install the recommended extensions when VS Code offers them (Python,
Python Debugger, Pylance, Ruff). The workspace settings select `.venv` as the interpreter, so run
`uv sync` first. With Qdrant and Ollama running (see [setup.md](setup.md#checking-the-setup); the
backend does not start without them), open **Run and Debug** and start:

- **Backend API + Streamlit UI** to start both with the debugger attached; stopping one stops
  both. The UI is ready first and reports the backend as not reachable until the backend has
  started; it retries every 2 s and shows the documents as soon as the backend answers.
  Document-list requests time out after 1 s so a stalled request cannot keep the panel blank
  during refreshes; a slow backend is retried automatically.
- **Backend API** or **Streamlit UI** to start one of them, for example to restart only the UI
  after a change in `docugraph.ui`.

They run the same commands as [Starting the API and the UI](setup.md#starting-the-api-and-the-ui)
from the project folder, so `.env` applies. Breakpoints work in backend and UI code. The test
explorer runs the default CPU tests.

## Project Layout

```text
src/docugraph/
  api/          HTTP API (FastAPI)
  ui/           Streamlit UI, talks to the API over HTTP only
  ingestion/    PDF extraction, chunking, indexing
  retrieval/    dense and hybrid (dense + BM25, fused with RRF) search with document filters,
                cross-encoder reranking (on by default)
  generation/   answer generation with validated citations, query rewriting
  evaluation/   evaluation sets, passage mapping, metrics, scoring and the run command
  answering.py  one search pass and an answer, or a knowledge gap
  adaptive.py   bounded LangGraph flow with at most one follow-up search
  services.py   builds the backend components for the API and the evaluation command
  config.py     settings from environment variables / .env
  startup_check.py  start-up check of model folders, Qdrant and Ollama
tests/
evaluation/     manually verified test questions per document, as tables and JSON (see its README)
  held-out/     questions reserved for the final evaluation; not used during development
examples/       redistributable demo manual (fictional product, CC0) for trying the application,
                and the scripted demo (see demo.md)
docs/           installation, configuration, evaluation and development notes; model details
  decisions/    architecture decision records
.vscode/        launch configurations, recommended extensions, workspace settings
```
