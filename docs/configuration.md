# Search and Answer Settings

The settings below are read from `.env` (see `.env.example`). Changing them needs only a restart
of the backend API, no re-import.

## Choosing the Search Method

`DOCUGRAPH_RETRIEVAL_MODE` in `.env` selects how questions search the documents:

- `hybrid` (default): dense search plus BM25 keyword search, fused with Reciprocal Rank Fusion
  (RRF).
- `dense`: similarity of embedding vectors only.

Both methods use the same imported vectors, so switching needs only a restart of the backend
API, no re-import. Hybrid is the default because it answered clearly more development questions
correctly in the
[Step 9 comparison](../evaluation/README.md#step-9-comparison-2026-10-13).

## Reranking

Reranking (on by default, `DOCUGRAPH_RERANK=true`): a small multilingual cross-encoder
(`mmarco-mMiniLMv2-L12-H384-v1`, download in [setup.md](setup.md#downloading-the-models))
reorders the best search hits of either method before they go to the answer model. It reads each
passage with its document's file name, so it can tell manuals apart. In the
[Step 10 comparison](../evaluation/README.md#step-10-comparison-2026-12-05) it ranked the evidence
better and gave no wrong answers (hybrid alone: 2), with about the same number of correct
answers, at about 0.8 s additional retrieval time per question on the CPU. Set
`DOCUGRAPH_RERANK=false` to switch it off; the reranker model folder is then not needed. Related
settings in `.env.example`: `DOCUGRAPH_RETRIEVAL_LIMIT` (final hits per question, default 5),
`DOCUGRAPH_HYBRID_CANDIDATES` (hits per hybrid search branch, 20), `DOCUGRAPH_RERANK_CANDIDATES`
(hits reranked, 10) and `DOCUGRAPH_RERANK_MAX_TOKENS` (reranker input limit, 512).

## Adaptive Answering

Adaptive answering (on by default, `DOCUGRAPH_ADAPTIVE_SEARCH=true`): a bounded LangGraph flow
searches at most twice. If the first answer reports a knowledge gap or cites passages it was
not given, the answer model rewrites the question into another search query, the search runs
once more with the same document filter, and that second answer is final; if the follow-up
fails, the first answer stands. In the
[Step 11 comparison](../evaluation/README.md#step-11-comparison-2026-12-06) it turned
two of three false refusals into correct answers without new wrong answers, at about 2 s per
follow-up; questions answered on the first pass take no longer. Set
`DOCUGRAPH_ADAPTIVE_SEARCH=false` to switch it off. Every answer lists its search
passes (query, retrieved and cited chunks, outcome, search, rewrite and answer times) and the
flow's decision reasons: in the API response (`passes`, `decisions`), in the evaluation case
records and in the cases CSV (`passes`, `search_queries`, `decisions`). The API also writes the
application's INFO log lines (searches, answers, decisions) to the terminal it runs in.

Timing totals (`retrieval_seconds`, `generation_seconds`) include work spent on a repeated
rewrite or a failed follow-up, while `passes` lists only completed searches with answers.
Failed attempts contribute the elapsed wall time of their failed stage.
