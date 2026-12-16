# Architecture

DocuGraph AI is a local application in two processes: a Streamlit UI and a FastAPI backend.
The UI holds no business logic; it talks to the backend over HTTP only. The backend uses two
local services, Qdrant (in Docker) for vectors and Ollama for the answer model. Everything else
runs inside the backend process.

## Components

```mermaid
flowchart LR
    User([User]) --> UI["Streamlit UI<br/>upload, document selection, questions"]
    UI -- "HTTP / JSON" --> API["FastAPI backend"]
    API --> Core
    Eval["Evaluation command"] --> Core
    subgraph Core["Backend components"]
        direction TB
        Import["Import pipeline<br/>Docling, chunking, embeddings"]
        Answer["Question answering<br/>search, reranking, LangGraph flow"]
    end
    Core --> SQLite[("SQLite<br/>documents, import status")]
    Core --> Files[("Files<br/>PDFs, extractions")]
    Core --> Qdrant[("Qdrant<br/>dense + keyword vectors")]
    Core --> Ollama["Ollama<br/>qwen3.5:4b on the GPU"]

    classDef service fill:#eef3fb,stroke:#5b7bb5
    class Qdrant,Ollama service
```

| Component | Module | Notes |
| --- | --- | --- |
| UI | `docugraph.ui` | Streamlit; also an evaluation view for stored runs |
| API | `docugraph.api` | FastAPI: `/documents` (import, status, list), `/questions`, `/evaluation/runs` |
| Import pipeline | `docugraph.ingestion` | runs in the background of the API process, one import at a time |
| Search | `docugraph.retrieval` | dense, hybrid (dense + BM25 with RRF), cross-encoder reranking |
| Answers | `docugraph.answering`, `docugraph.generation`, `docugraph.adaptive` | one search pass, or the bounded LangGraph flow |
| Evaluation | `docugraph.evaluation` | same components as the API, own storage, run records |
| Wiring | `docugraph.services`, `docugraph.config` | builds the components once from the settings |

SQLite is the source of truth for documents and their import status; Qdrant holds only the
search vectors with the chunk text and its provenance. The embedding model and the reranker run
on the CPU inside the backend; only the answer model uses the GPU, through Ollama.

## Import

```mermaid
flowchart LR
    PDF["PDF upload"] --> Register["Register<br/>SHA-256, duplicate check"]
    Register --> Extract["Docling extraction<br/>layout, tables"]
    Extract --> Chunk["Chunking<br/>max. 384 tokens,<br/>PDF page and section kept"]
    Chunk --> Dense["Dense vectors<br/>multilingual-e5-small"]
    Chunk --> Keywords["BM25 keyword vectors"]
    Dense --> Qdrant[("Qdrant")]
    Keywords --> Qdrant
    Qdrant --> Released["Status completed:<br/>released for search"]
```

A document moves from `pending` to `processing` to `completed` or `failed`. It becomes
searchable only when all of its chunks are indexed; a failed import removes the vectors it had
already written and keeps its error for the UI. A file with known content is reported as a
duplicate instead of being imported again. Each chunk keeps its document ID, PDF page positions
(counted from 1, not the printed page numbers) and headings, so every answer can cite them.
Table rows are written as `row header, column header = value`, so a value stays attributable.

## Answering a Question

```mermaid
flowchart TD
    Q["Question + selected documents"] --> Search
    subgraph Search["search"]
        direction LR
        D["Dense search<br/>20 candidates"] --> RRF["RRF fusion"]
        K["BM25 search<br/>20 candidates"] --> RRF
        RRF --> Rerank["Rerank the best 10<br/>cross-encoder on the CPU"]
    end
    Search -- "top 5 passages" --> Answer["answer<br/>qwen3.5:4b, JSON reply:<br/>status, answer, citations"]
    Answer --> Check{"Answered, and every<br/>citation is a given passage?"}
    Check -- yes --> Done["Answer with sources"]
    Check -- "no, first pass" --> Rewrite["rewrite<br/>one alternative search query"]
    Rewrite -- "new query" --> Search
    Check -- "no, second pass" --> Final["Final result:<br/>knowledge gap or unverified answer"]
```

`search`, `answer` and `rewrite` are the nodes of the LangGraph flow in `docugraph.adaptive`.

- **Document filter.** The selected documents restrict both search branches and the fused
  result; only completed documents are searched.
- **Grounding.** The prompt treats the passages as data, not instructions. The model must reply
  with JSON in a fixed schema (Ollama structured output, validated with Pydantic). A citation
  that does not match a passage given to the model makes the answer `unverified`.
- **Knowledge gap.** Whether the evidence is missing is decided by the answer step, not by a
  similarity threshold (see [decision 0003](decisions/0003-grounded-answers-and-knowledge-gaps.md)).
- **Bounds.** At most two search passes. A rewrite that repeats a searched query ends the flow.
  If the follow-up fails (Ollama or Qdrant error, invalid model reply), the first answer stands.
  The second answer is final, whatever its status.
- **Trace.** Every response lists its search passes (query, retrieved and cited passages,
  times) and the flow's decision reasons; the API logs them as well.

Without reranking (`DOCUGRAPH_RERANK=false`) the search node returns the fused hits directly;
without adaptive answering (`DOCUGRAPH_ADAPTIVE_SEARCH=false`) the flow stops after the first
answer. See [configuration.md](configuration.md).

## Decision Notes

| No. | Decision |
| --- | --- |
| [0001](decisions/0001-sqlite-with-sqlalchemy.md) | SQLite with SQLAlchemy for document metadata |
| [0002](decisions/0002-local-models.md) | Local models: `qwen3.5:4b` in Ollama, `multilingual-e5-small` on the CPU |
| [0003](decisions/0003-grounded-answers-and-knowledge-gaps.md) | Structured answers with checked citations; knowledge gaps from the answer step |
| [0004](decisions/0004-hybrid-search.md) | Hybrid search with language-neutral BM25 and RRF |
| [0005](decisions/0005-cross-encoder-reranking.md) | Cross-encoder reranking instead of FlashRank |
| [0006](decisions/0006-bounded-adaptive-flow.md) | Bounded adaptive flow with at most one follow-up search |
