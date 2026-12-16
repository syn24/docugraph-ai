# Installation and Operation

How to install DocuGraph AI, download the models, start it and use the UI. The short version is
the [quick start in the main README](../README.md#quick-start).

## Requirements

- Windows 11 or Linux. Tested on Windows 11 and on Ubuntu 24.04 in WSL 2; for Linux, see
  [On Linux](#on-linux).
- [uv](https://docs.astral.sh/uv/). uv installs the Python version pinned in `.python-version`
  automatically.
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) for Qdrant.
- [Ollama](https://ollama.com/) for answer generation.

Model details and licenses are in [models.md](models.md).

### On Linux

The commands in this guide are the same in a Linux shell, with three differences:

- Lines continued with a backtick (`` ` ``) in PowerShell end with a backslash (`\`) instead.
- Set an environment variable for one terminal with `export NAME=value` instead of
  `$env:NAME = "value"`; copy the configuration with `cp .env.example .env`.
- The demo and the browser tests need a browser: `uv run playwright install chromium`.

Install Ollama with its [Linux instructions](https://ollama.com/download/linux); it runs as a
service on port 11434, which the default configuration expects. Qdrant was tested with Docker
Desktop and its WSL 2 integration; Docker Engine with the Compose plugin should work the same
way but was not tested. In WSL, clone the project into the Linux file system (for example
`~/docugraph`), not under `/mnt/c` or `/mnt/d`: the Windows drives are much slower from WSL.

```powershell
uv sync                  # create .venv and install dependencies from uv.lock
```

PyTorch is installed as a CPU build on every platform (on Linux from PyTorch's CPU package index,
configured in `pyproject.toml`), and Docling, the embedding model and the reranker run on the CPU.
Only Ollama uses the GPU.

Configuration: copy `.env.example` to `.env` and adjust the values if needed. All settings are
described in `.env.example`; the search and answer settings in
[configuration.md](configuration.md).

## Downloading the Models

Download the models once (not part of the repository):

```powershell
ollama pull qwen3.5:4b
uv run docling-tools models download layout tableformer -o models/docling
uv run hf download intfloat/multilingual-e5-small `
  --revision 614241f622f53c4eeff9890bdc4f31cfecc418b3 `
  --include "*.json" --include "model.safetensors" --include "sentencepiece.bpe.model" `
  --exclude "onnx/*" --local-dir models/embeddings/multilingual-e5-small
```

`ollama pull` fetches the build the tag points to at that moment, which can be newer than the
documented one (see [models.md](models.md#build-history)); the start-up check below warns if it
differs. The other downloads are pinned to fixed revisions.

The reranker, used by default (see [configuration.md](configuration.md#reranking)):

```powershell
uv run hf download cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 `
  --revision 1427fd652930e4ba29e8149678df786c240d8825 `
  --include "*.json" --include "model.safetensors" --include "sentencepiece.bpe.model" `
  --local-dir models/rerankers/mmarco-mMiniLMv2-L12-H384-v1
```

## Checking the Setup

Start Qdrant (Docker Desktop must be running) and make sure Ollama is running, then check the
setup:

```powershell
docker compose up -d
uv run python -m docugraph.startup_check
```

The check reports, with a hint for each problem: the model folders, Qdrant, whether Ollama
answers at `DOCUGRAPH_OLLAMA_URL` (and, if not, whether it answers on its default port 11434
instead), whether the answer model is pulled and is the documented build
(`DOCUGRAPH_OLLAMA_MODEL_DIGEST`; a different build is a warning, because its answers can differ
from the documented evaluation), one timed sample answer and how much of the model fits into GPU
memory. It exits with 1 if a required check fails. On other hardware it
suggests performance settings first; model and context length are quality settings, and
changing them makes results incomparable with the documented evaluation.
The backend repeats the required checks at startup and logs warnings with their hints in its
terminal. A different answer-model build therefore stays visible without blocking startup.
HTTP errors, timeouts and invalid Ollama responses are reported with diagnostic hints.
If the sample answer succeeds but GPU status cannot be read, the check reports a warning
and leaves the GPU share unknown; this does not prevent the backend from starting.

If Windows reserves a default port (6333 for Qdrant, 11434 for Ollama), choose another port as
described in `.env.example` and set it in `.env`.

## Starting the API and the UI

Start the backend API, then the UI, each in its own terminal:

```powershell
uv run uvicorn docugraph.api.app:app      # API on http://127.0.0.1:8000, docs at /docs
uv run streamlit run src/docugraph/ui/app.py
```

The UI opens in the browser and talks to the API at `DOCUGRAPH_API_URL`. The API refuses to
start, with the same hints, while a model folder is missing or Qdrant or Ollama is not ready
(or the answer model is not pulled), so start those first. Run the API as a
single process: imports run in the background of that process. Restart the UI after code
changes in `docugraph.ui`, because Streamlit keeps imported modules loaded.

To start both from VS Code with the debugger attached, see
[development.md](development.md#in-vs-code).

## Using the UI

![Answer listing the filter-replacement steps, with its cited passage expanded](images/answer-procedure.png)

Select completed documents using the checkboxes beside their full names in the sidebar.
New completed imports are selected automatically; deselected documents stay deselected.
Imports run one at a time; a running import shows how long it has been running. A failed
import shows its error; after fixing the cause, import the same file again to retry.
Ask a question in the main area; it searches only the selected documents. The answer lists
its sources with file name and PDF page position (the page in the file, counted from 1, not
the printed page number); expand a source to read the passage. Without enough evidence the
UI reports a knowledge gap instead of an answer.

To try it out, import the demo manual
[`examples/ap-20-air-purifier-manual.pdf`](../examples/ap-20-air-purifier-manual.pdf) and ask one
of the questions listed in [examples/README.md](../examples/README.md), for example "How do I
replace the filter?" (screenshot above). With the Samsung test manual (see
[test-documents.md](test-documents.md)), ask "What is the display area of C32G5\*T\*?". The
answer (697.3 mm × 392.2 mm) cites PDF page 34; expand the source to compare it with the passage.

## Re-importing Documents After the Hybrid Search Update

Since 2026-10-11 every imported chunk also gets a keyword (BM25) vector for hybrid search.
Documents imported before that have none, and every question then fails with "The search index
cannot be used: Collection chunks was built before keyword search". New installations are not
affected. To fix it, import the documents again into new, empty storage:

1. Stop the backend API and the UI.
2. Open `.env` in the project folder (create it from `.env.example` if it does not exist) and
   add these three lines, or change their values if the lines already exist:

   ```text
   DOCUGRAPH_DATA_DIR=data/hybrid
   DOCUGRAPH_DATABASE_URL=sqlite:///data/hybrid/docugraph.sqlite3
   DOCUGRAPH_QDRANT_COLLECTION=chunks-hybrid
   ```

   Change all three together. The database records which files are imported, the data folder
   holds the PDFs and their extraction files, and the collection holds the search vectors. With
   only one or two changed, the application still considers the files imported and does not
   build new vectors. Any unused names work; the ones above are free.
3. Start the API and the UI again (see [Starting the API and the UI](#starting-the-api-and-the-ui)).
   The folder `data/hybrid/` and the collection are created automatically; the sidebar shows no
   documents yet.
4. Upload the PDFs again in the UI and wait until their status is completed. Then ask questions
   as before.

The old data (`data/docugraph.sqlite3`, `data/documents/` and the Qdrant collection `chunks`)
is left untouched. Removing the three lines from `.env` switches back to it, but questions on it
keep failing. Once you no longer need it, delete those files and the collection (Qdrant
dashboard at `http://127.0.0.1:<Qdrant port>/dashboard`). The evaluation command derives its own
storage from these settings (`data/hybrid/evaluation/`, collection `chunks-hybrid-evaluation`),
so its next run imports the evaluation documents into fresh storage as well.
