# 0003: Structured Answers with Checked Citations; Knowledge Gaps from the Answer Step

Status: accepted (2026-10-02, implemented in Step 6)

## Context

Users must be able to check where an answer comes from, and the application must not invent an
answer when the documents do not contain one. In the Step 4 trial the answer model mixed a
refusal marker into a free-text answer, used its own citation format and over-refused. A
similarity threshold could decide "no evidence" before the model is asked, but the best scores
of unanswerable questions lay inside the range of answerable ones for both embedding models
(e5: 0.81 to 0.88 against 0.80 to 0.89). The reranker scores overlap as well (Step 10).

## Options

1. **Free-text answers with citation markers**, parsed afterwards. Fragile, as the trial showed.
2. **Structured output with a status field**, validated in the backend, and a citation check
   against the passages that were actually given to the model.
3. **A score threshold** for knowledge gaps. Not separable on this data.
4. **A separate model call that grades the evidence.** One more call per question.

## Decision

The model must reply in JSON with `status` (`answered` or `insufficient_evidence`), `answer` and
`citations`; the JSON schema is sent to Ollama as the output format and the reply is validated
with Pydantic. Each passage gets a label (`S1`, `S2`, …). An answer whose citations all match a
given passage is `answered`; one without citations or with an unknown label is `unverified` and
shown with a warning. The knowledge gap comes from the model's `insufficient_evidence` status, or
from an empty search. The prompt states that the passages are data, not instructions.

## Consequences

- The UI shows file name, PDF page and section for every cited passage, and says that a citation
  shows the origin of an answer, not that it is correct.
- An invalid reply is an error the API reports, not a guessed answer.
- The check proves only that a cited passage was given to the model; it cannot detect a misread
  passage. Answer quality is measured separately, with manually confirmed verdicts.
- Knowledge-gap detection depends on the model: in the evaluation every unanswerable question
  was refused, but some answerable ones were refused too (false refusals). The adaptive flow
  ([0006](0006-bounded-adaptive-flow.md)) retries those once.
