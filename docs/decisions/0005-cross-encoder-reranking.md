# 0005: Cross-Encoder Reranking Instead of FlashRank

Status: accepted (selection 2026-10-14, default since 2026-12-06)

## Context

Hybrid search found the evidence within the top 5 for most cases, but often not at rank 1
(Recall@1 0.514). The plan named FlashRank for a small CPU reranker. Its only multilingual
model, `ms-marco-MultiBERT-L-12`, was tested first.

## Options

Reranking the hybrid hits of the 35 answerable development cases (Step 10 trial):

| Option | Recall@1 | Recall@5 | Time per question |
| --- | --- | --- | --- |
| No reranking | 0.514 | 0.871 | – |
| FlashRank MultiBERT, best 10 | 0.286 | 0.757 | 1.3 s |
| `mmarco-mMiniLMv2-L12-H384-v1`, best 10 | 0.671 | 0.800 | 0.7 s |
| `bge-reranker-v2-m3`, best 10 | 0.686 | 0.857 | 6.9 s |
| mMiniLM with the file name before each passage, best 10 | 0.786 | 0.929 | 0.7 s |

FlashRank ranked worse than no reranking; its scores saturated near 1.0 for every question, and
it downloads models at runtime. Without document names, both cross-encoders mixed up manuals
(a Samsung question got Dell instructions), because a chunk alone does not name its manual.

## Decision

Rerank the best 10 hybrid hits with `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` through
Sentence-Transformers on the CPU, with the file name stem in front of each passage. The reranker
only reorders: it never adds a passage, so the document filter and the release check stay with
the search. On by default; `DOCUGRAPH_RERANK=false` switches it off.

## Consequences

- In the Step 10 answer comparison: Recall@1 0.514 to 0.786, wrong answers 2 to 0, correct
  answers about the same (21 to 20 + 1), at about 0.8 s more per question.
- Unanswerable questions cannot be detected by reranker score either (see
  [0003](0003-grounded-answers-and-knowledge-gaps.md)).
- The file-name variant was designed after seeing a failure on the development set; the
  held-out evaluation has to confirm it.
- FlashRank is not a dependency.
