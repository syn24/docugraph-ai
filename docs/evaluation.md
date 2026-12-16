# Running the Evaluation

How to run the evaluation and browse its runs. The questions, metrics, scoring rule and results
are described in [evaluation/README.md](../evaluation/README.md).

With Qdrant and Ollama running (see [setup.md](setup.md)) and the development documents
downloaded (see [test-documents.md](test-documents.md)):

```powershell
uv run python -m docugraph.evaluation.run                      # all development cases
uv run python -m docugraph.evaluation.run --cases Q01,D02      # selected cases
```

The search method comes from `DOCUGRAPH_RETRIEVAL_MODE` (see
[configuration.md](configuration.md#choosing-the-search-method)), hybrid by default; set
`$env:DOCUGRAPH_RETRIEVAL_MODE = "dense"` for a dense run, and `$env:DOCUGRAPH_RERANK = "false"`
for a run without reranking. The run record names the method, search sizes and reranker, so runs
of all variants can use the same evaluation storage. Before the first question, the command
unloads the answer model in Ollama, so every run starts with a freshly loaded model and repeats
its answers exactly; a run therefore unloads a model the application may be using. With
`--fresh-model-per-case` it unloads the model before every case as well, so no answer depends on
the requests of earlier cases (for example the adaptive flow's query rewrites change later
answers otherwise). Case times then include loading the model, so compare run times with runs
made without this option.

The command uses its own storage (`data/evaluation/`, Qdrant collection `chunks-evaluation`), so
documents imported through the application are not touched; the first run imports the
development documents (several minutes). It prints the main metrics and writes a run record
to `runs/<run id>/run.json` and `cases.csv` (one row per case, UTF-8 with byte order mark for
spreadsheets). The held-out set is refused unless `--allow-held-out` is given. Metrics, scoring
rule and run record are described in [evaluation/README.md](../evaluation/README.md).

## Fresh Storage After Import Changes

Evaluation imports now have an `import-config.json` manifest in their data folder. It checks
the chunk budget, embedding and keyword-vector configuration, local model/tokenizer files,
import code (including `keywords.py`) and package versions before reusing cached documents.
A changed configuration, a manifest without the keyword-code hash, or a cache without a
manifest is rejected. Keep that cache and use a fresh data folder **and** collection together.
For example, in a separate evaluation PowerShell terminal (choose unused names):

```powershell
$env:DOCUGRAPH_DATA_DIR = "data/eval-v2"
$env:DOCUGRAPH_QDRANT_COLLECTION = "chunks-v2"
uv run python -m docugraph.evaluation.run
```

This creates `data/eval-v2/evaluation/` and `chunks-v2-evaluation`; the evaluation database is
derived from that data folder. Keep using these values for compatible later runs. Query and
answer settings can change without rebuilding imports. Model-file hashing adds startup work;
no models are downloaded. Run only one evaluation importer per storage location at a time.

## Answer Assessments

Each answer assessment must include `dataset_sha256`, copied from its run's `eval_set_sha256`.
Only verdicts for that exact dataset version are reused, including when browsing old runs.
Any dataset edit requires new verdicts, even for answer text that happens to stay identical.

## Browsing the Runs

To browse the runs, start the backend API (see [setup.md](setup.md#starting-the-api-and-the-ui),
from the project folder) and the evaluation view:

```powershell
uv run streamlit run src/docugraph/ui/evaluation.py
```

It lists all runs with their configuration and main metrics, and shows each run's cases with
expected and given answer, verdict and retrieved chunks; filter by outcome or language and
download the cases as CSV. Like the main UI, it reads everything through the API
(`GET /evaluation/runs`, `/evaluation/runs/{id}`, `/evaluation/runs/{id}/cases.csv`).

## Published Reference Runs

`evaluation/runs/` holds the records of the reference runs behind the published results: the
development set with the default pipeline and the four held-out variants, run on 2026-12-16 from
the first published commit (details in
[evaluation/README.md](../evaluation/README.md#held-out-comparison-2026-12-14)). Each folder has
`run.json` and `cases.csv`; GitHub shows the CSV as a table. To browse them in the evaluation
view, start the API with the runs folder set to them:

```powershell
$env:DOCUGRAPH_RUNS_DIR = "evaluation/runs"
uv run uvicorn docugraph.api.app:app
```

New runs still go to `runs/`, which is not versioned.
