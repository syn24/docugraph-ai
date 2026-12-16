# 0006: Bounded Adaptive Flow with at Most One Follow-Up Search

Status: accepted (2026-12-06)

## Context

After reranking, three answerable development questions were still refused, although a
differently worded search could find their evidence. An agent loop that searches until it is
satisfied would be unpredictable in run time and could repeat itself; the project rules limit
adaptive search to two passes in total.

## Options

How to decide that a follow-up is needed:

1. **Reuse the validated answer:** follow up when the answer is a knowledge gap or its citations
   are unverified. No extra cost when the first answer stands.
2. **A separate model call that grades the evidence.** One more call for every question.
3. **A reranker score threshold.** The scores are uncalibrated and overlap (see
   [0005](0005-cross-encoder-reranking.md)).

## Decision

A LangGraph `StateGraph` with three nodes: `search`, `answer`, `rewrite`. If the first answer is
a knowledge gap or unverified, the answer model rewrites the question into one alternative
search query, and the search runs again with the same document filter. The second answer, for
the user's original question, is final. Limits: at most two search passes, enforced in the
answer node and backed by LangGraph's step limit; a rewrite that repeats a searched query ends
the flow. If the rewrite, the second search or the second answer fails, the first answer stands.
Every response lists its passes and decision reasons. On by default;
`DOCUGRAPH_ADAPTIVE_SEARCH=false` switches it off.

## Consequences

- In the Step 11 comparison: false refusals 3 to 1, correct answers 20 + 1 to 22 + 1, no new
  wrong answers. A follow-up took 1.7 s (median); questions answered on the first pass take no
  longer.
- All seven unanswerable questions take the follow-up and are still refused, so they cost the
  extra time.
- The rewrite can corrupt model numbers (one rewrite turned "P3421W" into "P3421VESA").
- Rewrite requests change the answer model's reused prompt state, so evaluation runs compare
  variants with a freshly loaded model per case.
- This is not self-correction: the flow tries one more search, it does not check facts.
