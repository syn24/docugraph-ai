# 0004: Hybrid Search with Language-Neutral BM25 and RRF

Status: accepted (2026-10-13)

## Context

Dense search with `multilingual-e5-small` missed evidence that shares exact words with the
question, such as model numbers, menu names and technical terms. In the Step 8 baseline the
evidence of 11 of 20 failed cases never reached the answer model. The application knows neither
a document's nor a question's language, and the manuals mix both.

## Options

Compared on the 35 answerable development cases (Step 9 trial and comparison; answers only for
the variants that were run end to end):

| Option | Recall@5 | Result |
| --- | --- | --- |
| Dense e5 only (baseline) | 0.73 | 15 correct answers |
| e5 + BM25 with per-language stemming and stopwords | 0.87 | needs the language of every text |
| e5 + BM25, language-neutral (no stemming, no stopwords) | 0.87 | 22 correct answers |
| e5 + BGE-M3 learned sparse weights | 0.76 | weakest keyword variant |
| BGE-M3 dense + language-neutral BM25 | 0.93 | 19 correct answers, twice the import time |

## Decision

Search runs a dense branch and a BM25 keyword branch (20 candidates each) in Qdrant and fuses
them with Reciprocal Rank Fusion (`k` 60). BM25 uses lowercase Unicode words without stemming or
stopwords; the term weights are computed in `docugraph.keywords`, with collection-wide IDF from
Qdrant. The document filter is applied to both branches and to the fused result. Equal fusion
scores are ordered by document hash and chunk position, so results are repeatable. Hybrid is
the default; `DOCUGRAPH_RETRIEVAL_MODE=dense` switches back.

## Consequences

- Correct answers rose from 15 to 22 of 35; wrong answers fell from 7 to 2.
- Better ranking (BGE-M3) did not mean better answers, so the faster e5 stays.
- Without stemming, a question that uses only part of a German compound word can miss the
  keyword match; dense search still covers it.
- Collections built before this change have no keyword vectors and must be imported again.
- The questions were written while reading the manuals and share their wording, which favours
  keyword search; the held-out evaluation has to confirm the gain.
