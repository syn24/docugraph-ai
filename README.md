# DocuGraph AI

Ask questions about your PDF manuals and get answers you can check. DocuGraph AI retrieves
passages from the selected documents and asks a local model to answer with citations to file
name, PDF page and section. The model is instructed to use these passages and report a
knowledge gap when they do not contain the answer. Answers can still be incomplete or
incorrect. Everything runs locally: no paid API, no cloud service, no document leaves the
machine.

![A German question about an English manual, answered from the specification table on PDF page 5 with the cited passage expanded](docs/images/answer-german.png)

*A German question about the English [demo manual](examples/README.md): the weight comes from
a specification table that compares two models, and the cited passage shows where.*

**Demo** (56 seconds, silent): the demo manual is imported and four questions are asked, including
one in German and one the manual cannot answer. The same clip is in the repository as
[docs/media/docugraph-demo.mp4](docs/media/docugraph-demo.mp4).

https://github.com/user-attachments/assets/9553767c-2e60-490f-ba53-ff3f5d82c2b0

**Status:** working application (import, search, grounded answers, UI, evaluation). A CI
workflow runs lint and the CPU tests on GitHub ([docs/development.md](docs/development.md)).

## Features

- **PDF import** with structure extraction (headings, tables, lists) by Docling. Imports run in
  the background with a visible status; duplicate files are detected, and incomplete imports
  are never searched.
- **Grounded answers with checked citations.** Each answer cites its passages with document,
  PDF page position (counted from 1, distinct from the printed page number) and section. An
  answer that cites nothing, or cites a passage the model was not given, is marked as not
  verified.
- **Knowledge gaps** when the model reports insufficient evidence:

  ![The price question is answered with a knowledge gap, because the manual states no price](docs/images/knowledge-gap.png)

- **Document filter:** questions search only the documents selected in the sidebar.
- **English and German** documents and questions, with one multilingual embedding model.
- **Reproducible evaluation** with 44 manually verified development cases, retrieval metrics,
  answer verdicts and a browsable run history.

## How It Works

1. **Import.** Docling extracts the PDF's structure. The text is split into chunks that keep
   document, PDF page and section. Each chunk gets a dense vector (`multilingual-e5-small`) and
   a BM25 keyword vector, both stored in Qdrant; document and import status live in SQLite.
2. **Search.** A question runs dense and keyword search over the selected documents and fuses
   both rankings with Reciprocal Rank Fusion (RRF).
3. **Reranking.** A small multilingual cross-encoder (`mmarco-mMiniLMv2-L12-H384-v1`, CPU)
   reorders the best 10 hits; the top 5 go to the answer model.
4. **Answer.** `qwen3.5:4b` in Ollama is instructed to answer only from these passages and cite
   them. The backend checks that every citation refers to a passage the model was given;
   it does not check whether the passage supports the answer.
5. **Adaptive follow-up.** If the answer is a knowledge gap or its citations fail the check, a
   bounded LangGraph flow rewrites the question and searches once more, with the same document
   filter. There are never more than two searches.

FastAPI serves the backend; the Streamlit UI talks to it over HTTP only. Search method,
reranking and the follow-up can be switched in `.env` (see
[docs/configuration.md](docs/configuration.md)). Diagrams of the components, the import and the
question flow, and the reasons behind the main choices, are in
[docs/architecture.md](docs/architecture.md).

## Results on the Development Set

Measured on 35 answerable and 7 unanswerable development cases (three manuals, English and
German), excluding two cases whose evidence the PDF extraction loses. Each step was compared
with the previous pipeline on the same cases, with a fixed seed.

| Pipeline | Correct | Partial | Wrong | False refusals |
| --- | --- | --- | --- | --- |
| Dense search (baseline) | 15 | 8 | 7 | 5 |
| Hybrid search (dense + BM25, RRF) | 22 | 8 | 2 | 3 |
| Hybrid search, rerun on a newer Ollama version | 21 | 9 | 2 | 3 |
| + cross-encoder reranking | 20 + 1 | 11 | 0 | 3 |
| + adaptive follow-up search | 22 + 1 | 11 | 0 | 1 |
| Same pipeline, new build of `qwen3.5:4b` (current default) | 23 + 1 | 10 | 0 | 1 |

All 7 unanswerable cases were refused in every run. "+ 1" is an answer that is correct but
whose citations do not cover all of the reference evidence. The coding agents proposed the
answer verdicts; the author confirmed every one manually against the PDFs. The first two rows
come from the Step 9 comparison, the next two from Step 10, the fifth from Step 11 and the last
from a rerun on 2026-12-08; Ollama versions, model builds and run settings differ between them,
so compare rows within a step. Full results,
metrics and the scoring rule are in [evaluation/README.md](evaluation/README.md).
All rows except the last used an earlier build of `qwen3.5:4b`. The Ollama tag has since moved
to a new build (see [docs/models.md](docs/models.md#build-history)); the last row repeats the
default pipeline with it
([comparison](evaluation/README.md#model-build-change-2026-12-08)).

The 35 scored answerable cases represent 21 independent questions; the full 44-case development
set represents 26. Differences of one or two cases are not meaningful on this small set.

## Results on the Held-out Manual

A refrigerator manual from a different domain (Bosch `KGN..`, English and German editions) was
kept out of all development decisions and run once at the end, with the same four pipeline
variants and the current model build: 18 answerable and 2 unanswerable cases.

| Pipeline | Correct | Partial | Wrong | False refusals | Recall@1 |
| --- | --- | --- | --- | --- | --- |
| Dense search | 13 | 3 | 1 | 1 | 0.67 |
| Hybrid search (dense + BM25, RRF) | 13 | 4 | 0 | 1 | 0.64 |
| + cross-encoder reranking | 14 | 4 | 0 | 0 | 0.94 |
| + adaptive follow-up search (current default) | 14 | 4 | 0 | 0 | 0.94 |

Both unanswerable cases were refused in every run. Reranking carried over clearly: it put
evidence at the top for every answerable case and removed the remaining false refusal. Hybrid
search, the largest gain on the development set, made no difference here, and the adaptive
follow-up changed no answer because no false refusal was left to recover. Three of the four
remaining partial answers omit or misstate a condition from the cited passage; the fourth is a
retrieval miss. These are 10 independent
questions on one manual; the author confirmed every verdict
([details](evaluation/README.md#held-out-comparison-2026-12-14)).

## Quick Start

Requirements: Windows or Linux, [uv](https://docs.astral.sh/uv/),
[Docker Desktop](https://www.docker.com/products/docker-desktop/) and
[Ollama](https://ollama.com/). Full instructions: [docs/setup.md](docs/setup.md).

1. Install the dependencies and download the models (the download commands are in
   [docs/setup.md](docs/setup.md#downloading-the-models)):

   ```powershell
   uv sync
   ```

2. Start Qdrant and check the setup (Ollama must be running):

   ```powershell
   docker compose up -d
   uv run python -m docugraph.startup_check
   ```

3. Start the backend API and the UI, each in its own terminal:

   ```powershell
   uv run uvicorn docugraph.api.app:app
   uv run streamlit run src/docugraph/ui/app.py
   ```

   A different answer-model build produces a warning with guidance in the backend terminal;
   the backend still starts. See [the setup guide](docs/setup.md#checking-the-setup).

4. In the UI, import [`examples/ap-20-air-purifier-manual.pdf`](examples/ap-20-air-purifier-manual.pdf)
   and ask "How do I replace the filter?". More questions to try are in
   [examples/README.md](examples/README.md). To run all of them as a scripted, self-checking
   demo, see [docs/demo.md](docs/demo.md).

## Limitations

- **Small evaluation.** 26 independent development questions on three technical manuals and 10
  held-out questions on a fourth. The results do not establish a general quality level.
- **Partial answers are common.** The 4B answer model often leaves out a required step or
  condition (10 of 35 development cases with the current build), or ignores a model restriction.
- **A citation shows where an answer comes from, not that it is correct.** The citation check
  catches invented sources, not a misread passage.
- **Digital PDFs only.** There is no OCR for scanned pages, and Docling can drop table cells
  (one known case in the test manuals).
- **Same-language evaluation.** The evaluation asks every question in its document's language.
  Cross-language questions such as the screenshot above work in trials but are not measured.
- **Local single-user application.** No authentication; tested on Windows 11 and on Ubuntu 24.04 in WSL 2. Imports run one
  at a time and take minutes for long manuals (about 8 minutes for the five development PDFs,
  279 pages).

## Documentation

| Topic | Where |
| --- | --- |
| Installation, model downloads, starting and using the application | [docs/setup.md](docs/setup.md) |
| Scripted demo and recording the demo clip | [docs/demo.md](docs/demo.md) |
| Search method, reranking and adaptive answering settings | [docs/configuration.md](docs/configuration.md) |
| Models, versions and licenses | [docs/models.md](docs/models.md) |
| Test documents (download links and hashes) | [docs/test-documents.md](docs/test-documents.md) |
| Running and browsing the evaluation | [docs/evaluation.md](docs/evaluation.md) |
| Evaluation questions, metrics, scoring and results | [evaluation/README.md](evaluation/README.md) |
| Current results, hardware, timings and reference configuration | [docs/measurements.md](docs/measurements.md) |
| Tests, VS Code and project layout | [docs/development.md](docs/development.md) |
| Architecture diagrams and decision notes | [docs/architecture.md](docs/architecture.md), [docs/decisions/](docs/decisions/) |

## License

The code is released under the [MIT License](LICENSE). The demo manual in `examples/` is
dedicated to the public domain under CC0 1.0 (see [examples/README.md](examples/README.md)). The
test manuals are third-party documents and not part of the repository
([docs/test-documents.md](docs/test-documents.md)); the models keep their own licenses
([docs/models.md](docs/models.md)).
