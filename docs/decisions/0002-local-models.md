# 0002: Local Models for Answers and Embeddings

Status: accepted (2026-10-02)

## Context

The application must run without a paid API or subscription, and documents must not leave the
machine. The target hardware is a desktop PC with an 8 GB GPU that other programs share. The
manuals and questions are in English and German. The answer model has to follow a strict output
format and refuse when the sources do not contain the answer.

## Options

1. **Answer model `qwen3.5:4b` (Q4_K_M, 3.4 GB) in Ollama.** Apache 2.0, multilingual, supports
   structured output; small enough to leave room for an 8192-token context.
2. **A larger local model (8B and up).** Not tested: an 8B model needs about 5 GB before any
   context, and 9 GB models do not fit at all.
3. **Embeddings `multilingual-e5-small` on the CPU.** MIT, 384 dimensions, 471 MB.
4. **Embeddings `BGE-M3` on the CPU.** MIT, better dense ranking, especially across languages,
   but about ten times slower per chunk (2.2 GB).

## Decision

Answers come from `qwen3.5:4b` through Ollama on the GPU with `num_ctx` 8192, `num_predict` at
most 512, temperature 0.1, a fixed seed and thinking mode off. Embeddings come from
`multilingual-e5-small` on the CPU, with the model card's `query: ` and `passage: ` prefixes.
All model paths and names are settings, so another model is a configuration change.

## Consequences

- Measured in Step 4: the answer model stays fully on the GPU, about 4.1 GB at `num_ctx` 8192,
  and answers in 1 to 2 s. A whole manual is embedded in 4 to 5 s, a query in 13 ms.
- Thinking mode multiplies answer time (8 s instead of 0.4 s in a trial), so it is off.
- A 4B model leaves out required steps or conditions fairly often; partial answers are the most
  common error in the evaluation.
- Retrieval across languages is weaker with e5 (a German question about an English manual).
  BGE-M3 was compared again in Step 9 (see [0004](0004-hybrid-search.md)) and not adopted.
- Model details, revisions and licenses are recorded in [models.md](../models.md).

Revisit for a machine with more GPU memory, or if the held-out evaluation shows that answer
quality, not retrieval, limits the results.
