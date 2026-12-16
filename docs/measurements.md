# Measurements, Hardware and Configuration

The current measured results in one place, with the machine and the exact configuration that
produced them. How the results were obtained, the per-case findings and the history of every
step are in [evaluation/README.md](../evaluation/README.md).

## Hardware and Software

All measurements come from one desktop PC:

| Component | Version |
| --- | --- |
| CPU | AMD Ryzen 7 5700X, 8 cores / 16 threads |
| RAM | 32 GB |
| GPU | NVIDIA GeForce RTX 3060 Ti, 8 GB, shared with other programs (about 2 GB in use before the answer model loads) |
| Operating system | Windows 11 |
| Python | 3.13.15 (uv-managed) |
| Ollama | 0.40.22, runner `llamacpp` (reference runs of 2026-12-16) |
| Qdrant | 1.19.1 (Docker) |
| Main packages | docling 2.132.0, docling-core 2.99.0, sentence-transformers 6.1.0, transformers 5.18.0, torch 2.14.1 (CPU), qdrant-client 1.19.1 |

Only the answer model runs on the GPU. Extraction, embeddings, BM25 and reranking run on the CPU
inside the backend.

## Reference Configuration

The default pipeline, as recorded in the reference runs below. Every value is a setting in
`.env.example` or fixed by the pinned model files; changing a quality-relevant one makes the
results incomparable.

| Part | Setting |
| --- | --- |
| Extraction and chunks | Docling, chunks of at most 384 tokens of the embedding model |
| Dense search | `multilingual-e5-small` (384 dimensions; prefixes `query: ` / `passage: `; weights SHA-256 `1a55775f5344…`) |
| Keyword search | BM25 weights from `docugraph.keywords` (language-neutral, no stemming or stop words), scored by Qdrant |
| Fusion | Reciprocal Rank Fusion of 20 candidates per branch |
| Reranking | `mmarco-mMiniLMv2-L12-H384-v1` cross-encoder on the 10 best hybrid hits, at most 512 tokens per pair (weights SHA-256 `5daeca2481a7…`) |
| Final hits | 5 passages per question, at most 4000 tokens of context |
| Answer model | `qwen3.5:4b`, Ollama build `d8b0f5e9760c…`, `num_ctx` 8192, `num_predict` 512, temperature 0.1, seed 42, thinking off |
| Adaptive answering | at most one follow-up search after a knowledge gap or unverified citations |

Model sources, licenses and file hashes are in [models.md](models.md); the settings are explained
in [configuration.md](configuration.md).

## Results

Answer verdicts were proposed by Claude Code, reviewed by Codex where noted in the evaluation
notes, and confirmed manually by the author. "Correct" counts only answers whose citations cover
all reference evidence; "+ 1" is a correct answer with incomplete citations.

| Measure | Development set | Held-out manual |
| --- | --- | --- |
| Documents | 3 manuals, 5 PDFs, 279 pages (EN/DE) | 1 manual, 2 PDFs, 56 pages (EN/DE) |
| Cases (independent questions) | 44 (26) | 20 (10) |
| Correct | 23 + 1 of 35 scored answerable | 14 of 18 answerable |
| Partial | 10 | 4 |
| Wrong | 0 | 0 |
| False refusals | 1 | 0 |
| Correct refusals | 7 of 7 | 2 of 2 |
| Recall@5 / MRR | 0.94 / 0.86 | 0.97 / 1.00 |
| Run | [`20261216T151351Z-development`](../evaluation/runs/20261216T151351Z-development/) | [`20261216T153355Z-held-out`](../evaluation/runs/20261216T153355Z-held-out/) |

The development set excludes two cases from the rates because the PDF extraction loses their
evidence. The comparison of all pipeline variants is in the
[README](../README.md#results-on-the-development-set) and in
[evaluation/README.md](../evaluation/README.md#held-out-comparison-2026-12-14).

## Time and Memory

| Measure | Development set | Held-out manual |
| --- | --- | --- |
| Time per question, median (max), single search pass | 2.5 s (3.1 s) | 1.7 s (2.3 s) |
| of which search, rerank included (median) | 1.1 s | 0.5 s |
| Follow-up search when taken, median (range) | 2.1 s (1.9–2.6 s), 10 of 44 cases | 1.5 s (1.3–1.6 s), 2 of 20 cases |
| Loading the answer model | about 3 s, once per backend start or after Ollama unloads it | |
| Import | about 8 min for 279 pages | about 33 s per 28-page PDF |

Times per question exclude loading the answer model: the reference runs reload it before every
case so that no answer depends on earlier ones (`--fresh-model-per-case`). For cases with a
follow-up search, the follow-up time is the sum of the query rewrite, the second search and the
second answer. The first development question after the import took 12.1 s without model
loading and is left out of the median and maximum (probably the CPU-side models warming up; not
investigated). Import times are the run time minus the question time of the reference runs, which
imported into fresh storage. The figures come from the published reference runs of 2026-12-16;
the original runs before publication gave identical answers and retrieval, with times per question
about 0.2 s lower on the development set (Ollama 0.40.21).

GPU memory (2026-12-14, build `d8b0f5e9760c…`, Ollama 0.40.21, `num_ctx` 8192): Ollama reports
3.1 GiB, all of it on the GPU; total GPU memory use rises by about 3.9 GiB including the CUDA
runtime. The model therefore fits on an 8 GB card next to about 4 GB used by other programs.

## Reproducing the Results

Requirements: the setup in [setup.md](setup.md), the test documents with matching hashes
([test-documents.md](test-documents.md)) and the answer-model build above. `ollama pull` does not
pin a build; the start-up check warns if the pulled build differs (see
[models.md](models.md#build-history)).

Use fresh storage for the held-out manual, so that the development storage is not touched. In a
separate PowerShell terminal:

```powershell
# Development set, default pipeline
uv run python -m docugraph.evaluation.run --fresh-model-per-case

# Held-out manual: the four variants of the comparison
$env:DOCUGRAPH_DATA_DIR = "data/held-out"
$env:DOCUGRAPH_QDRANT_COLLECTION = "chunks-held-out"
$set = "evaluation/held-out/held-out-set.json"

$env:DOCUGRAPH_RETRIEVAL_MODE = "dense"; $env:DOCUGRAPH_RERANK = "false"; $env:DOCUGRAPH_ADAPTIVE_SEARCH = "false"
uv run python -m docugraph.evaluation.run --set $set --allow-held-out --fresh-model-per-case
$env:DOCUGRAPH_RETRIEVAL_MODE = "hybrid"
uv run python -m docugraph.evaluation.run --set $set --allow-held-out --fresh-model-per-case
$env:DOCUGRAPH_RERANK = "true"
uv run python -m docugraph.evaluation.run --set $set --allow-held-out --fresh-model-per-case
$env:DOCUGRAPH_ADAPTIVE_SEARCH = "true"
uv run python -m docugraph.evaluation.run --set $set --allow-held-out --fresh-model-per-case
```

Each run prints its metrics and writes `runs/<run id>/run.json` and `cases.csv`. Answers that
are identical to the assessed ones receive the confirmed verdicts automatically; a different
answer stays `pending`. On the same build and settings, repeated fresh-start runs gave identical
answers on this machine. Other GPUs, drivers or Ollama versions may change answers and times.
Reproducing the held-out results does not change the rule that nothing is tuned on them.

## Not Measured

- Other hardware, operating systems or GPU drivers; CPU-only answer generation.
- More than one seed per configuration; the spread between seeds is unknown.
- Questions in a language other than the document's (they work in trials, see the README).
- Several users or concurrent imports; long documents beyond 77 pages.
- Scanned PDFs (no OCR).
