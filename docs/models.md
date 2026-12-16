# Models

Models used or evaluated by DocuGraph AI, with pinned versions, limits and usage rules.
Models are not part of the repository; they are downloaded to `models/` (Docling, embeddings, rerankers)
or managed by Ollama. Checked on 2026-10-02.

## Overview

| Role | Model | Status | License | Version pin |
| --- | --- | --- | --- | --- |
| Answer generation | `qwen3.5:4b` via Ollama (upstream `Qwen/Qwen3.5-4B`) | Baseline | Apache 2.0 | Ollama digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04` (pulled 2026-12-08, checked by the start-up check); earlier build used up to Step 11 in "Build History" below |
| Embeddings | `intfloat/multilingual-e5-small` | Baseline | MIT | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| Embeddings (dense + sparse) | `BAAI/bge-m3` | Dense: tested option, not the default (Step 9 comparison); sparse: rejected | MIT | `5617a9f61b028005a4858fdac845db406aefb181` |
| Keyword search | BM25 (`docugraph.keywords`, IDF from Qdrant) | Baseline for hybrid search (Step 9) | Own code; Qdrant Apache 2.0 | `KeywordConfig` recorded in each collection |
| Reranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | Selected in the Step 10 trial; on by default after the Step 10 comparison (`DOCUGRAPH_RERANK`) | Apache 2.0 | `1427fd652930e4ba29e8149678df786c240d8825` |
| Reranking | FlashRank `ms-marco-MultiBERT-L-12`; `BAAI/bge-reranker-v2-m3` | Tested in the Step 10 trial, rejected | CC-BY-SA (FlashRank repository); Apache 2.0 | FlashRank 0.2.10; `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e` |
| PDF layout | `docling-project/docling-layout-heron` | Baseline | Apache 2.0 | `8f39ad3c0b4c58e9c2d2c84a38465abf757272d8` |
| PDF layout (ONNX) | `docling-project/docling-layout-heron-onnx` | Downloaded with Docling's layout models | Apache 2.0 | `40bde044036bb181c130ddf6c51792187268748f` |
| Table structure | `docling-project/docling-models` (TableFormer) | Baseline | CDLA-Permissive-2.0, Apache 2.0 | `fc0f2d45e2218ea24bce5045f58a389aed16dc23` |

## Answer Generation: `qwen3.5:4b`

- Format: GGUF, Q4_K_M quantization; 4.2B parameters (GGUF metadata), model layer 2.5 GB plus a 0.6 GB vision layer, 3.3 GB in `ollama list`; 3.1 GiB in GPU memory at `num_ctx` 8192 (confirmed for build `d8b0f5e9760c…` with Ollama 0.40.21 on 2026-12-14; see [measurements.md](measurements.md#time-and-memory)). Only text input is used.
- Model context: 262144 tokens. Configured limits: `num_ctx` 8192, `num_predict` at most 512.
- Thinking mode is on by default and must be disabled per request (`think: false`); it multiplies output tokens and run time.
- No prompt prefixes. Ollama applies the model's chat template.
- Ollama default sampling parameters: temperature 1, top_k 20, top_p 0.95, presence_penalty 1.5. Grounded answering uses a low temperature (0.1 in the trials).
- Fixed seed (2026-10-08): every request sends `seed` 42 (`DOCUGRAPH_OLLAMA_SEED`). On Ollama 0.40.1 with the llama.cpp runner on the GPU, five identical requests at temperature 0.1 gave four different answers without a seed and one identical answer with seed 42. One seed is one sample: when two variants score close, compare them with further seeds.
- Ollama runtime (2026-10-08): up to 0.35 Ollama ran the model with its own engine and listed it under manifest digest `2a654d98e6fb…`. After the update to 0.40.1, the first request converted it ("local compat GGUF migration") into a copy for the llama.cpp runner: Ollama now lists two models named `qwen3.5:4b` (manifest `3c3adf637187…`, runner `ggml`, and `96f38c742e0a…`, runner `llamacpp`) and answers with the converted copy. The original blob was unchanged by this migration. Results from before and after the update come from different runtimes. Evaluation runs record the digest and runner of the loaded model (`/api/ps`); the Step 8 baseline used `96f38c742e0a…` with runner `llamacpp`.

### Build History

An Ollama tag is not a version pin: `ollama pull qwen3.5:4b` fetches the build the tag points to at that moment and removes the previous build's layers. The Ollama library offers no way to pull an earlier build.

| Build (Ollama digest) | Model blob | Used for | Status |
| --- | --- | --- | --- |
| `96f38c742e0a…` (llamacpp copy of manifest `2a654d98e6fb…`) | `sha256:81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490`, 4.7B parameters reported incl. vision encoder; upstream revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Steps 4 to 11, every result in `evaluation/README.md` up to the Step 11 comparison | Replaced on 2026-12-08 by a `ollama pull` during the fresh-install check; no local copy remains |
| `d8b0f5e9760c…` | `sha256:a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50`, 4.2B parameters (base model `Qwen/Qwen3.5-4B-Base` per GGUF metadata) | From 2026-12-08 | Current; `DOCUGRAPH_OLLAMA_MODEL_DIGEST` default |

`docugraph.startup_check` compares the pulled build with `DOCUGRAPH_OLLAMA_MODEL_DIGEST` and warns when they differ, so a moved tag is noticed before results are compared.

## Embeddings: `multilingual-e5-small` (baseline)

- 384 dimensions, mean pooling, normalised embeddings; compare with cosine similarity (dot product).
- Input limit: 512 tokens; longer input is truncated. Chunks must stay below this limit including the prefix.
- Required prefixes: `query: ` for questions, `passage: ` for document chunks, also for German text.
- Cosine scores cluster between about 0.7 and 1.0; only their order is meaningful. A score threshold cannot detect unanswerable questions.
- Download: safetensors weights, configuration and tokenizer files only (471 MB).

## Embeddings: `bge-m3` (tested option)

- Dense: 1024 dimensions, CLS pooling, normalised. Sparse: one weight per token from a 1024 → 1 linear layer with ReLU (`sparse_linear.pt`), computed in the same forward pass.
- Input limit: 8192 tokens. No query/passage prefixes.
- Sentence-Transformers loads only the dense part; sparse vectors need `FlagEmbedding` or an own implementation.
- About ten times slower than `multilingual-e5-small` on CPU. Only `pytorch_model.bin` weights are published (no safetensors).
- Download: PyTorch weights, sparse layer, configuration and tokenizer files (2.2 GB).
- Same XLM-R tokenizer as `multilingual-e5-small` (identical token IDs), so chunks built for e5 fit; the dense part runs through `Embedder` with the model path changed and both prefixes empty.
- Step 9 trial (2026-10-11, development set): dense retrieval clearly better than e5 (MRR 0.724 vs. 0.597; with BM25 0.881 vs. 0.737); 13 times slower import (1.6 vs. 20.7 chunks/s). The sparse part was the weakest representation and is not used.
- Step 9 comparison (2026-10-13, answers; reviewed by Codex and manually confirmed by the author on 2026-10-14): hybrid with BGE-M3 ranks evidence higher than hybrid with e5 (MRR 0.82 vs. 0.70) but answered fewer cases correctly (19 vs. 22 of 35 after review; 1 vs. 2 wrong, 2 vs. 3 false refusals), and its import took 14.8 instead of 7.8 minutes. Not adopted; e5 stays the default. To use it: `DOCUGRAPH_EMBEDDING_MODEL_PATH=models/embeddings/bge-m3`, both prefixes empty, fresh storage. Details in `evaluation/README.md`, "Step 9 Comparison".

## Keyword Search: BM25

- No model: `docugraph.keywords` turns a chunk's embedding text (headings + text) into BM25 term-frequency weights (`k1` 1.2, `b` 0.75, `avg_len` 100 tokens; the development chunks average 107) and a question into weight 1 per distinct token. Qdrant multiplies with the collection's inverse document frequency (IDF modifier of the `keywords` sparse vector), so the dot product is the BM25 score.
- Language-neutral: lowercase Unicode words, no stemming, no stopword list. Documents and questions carry no language; on the development set this matched per-language stemming in the fused search at cutoff 5. German compound words are not split: a question that uses only part of a compound matches only through its other words.
- Token IDs use BLAKE2b with `digest_size=4`, interpreted as unsigned big-endian integers (stable across processes; rare collisions merge two tokens). This differs from truncating a full-length BLAKE2b digest. Changing tokenization or IDs requires a new `tokenizer_version` in `KeywordConfig` and a re-import.
- Qdrant 1.15.3 and later can also compute BM25 itself (`models.Document(model="qdrant/bm25")`, client option `cloud_inference=True`); the trial used it. The local implementation matched BM25-only recall@5 (0.771), with slightly different MRR (0.651 vs. 0.650; one rank differed by one). Fused rankings also differed. Server-side BM25 is not used because Qdrant's in-memory mode in the CPU tests cannot compute it.

## Reranking: `mmarco-mMiniLMv2-L12-H384-v1` (selected)

- Cross-encoder: scores each question/passage pair; 12 layers, hidden size 384, 118M parameters, one relevance logit (higher is more relevant; not a probability).
- Multilingual MiniLM trained on mMARCO (MS MARCO translated into 14 languages, including German).
- Same XLM-R tokenizer as `multilingual-e5-small` (identical token IDs), so a question plus a chunk of at most 384 tokens stays under the 512-token input limit; no pair was truncated in the trial.
- Runs through Sentence-Transformers `CrossEncoder` on the CPU; no additional package. `docugraph.retrieval.rerank` wraps the dense or hybrid search: it reranks the best `DOCUGRAPH_RERANK_CANDIDATES` hits (10) and passes `DOCUGRAPH_RETRIEVAL_LIMIT` (5) on.
- Pass the document name in front of the chunk text: without it the model cannot tell manuals apart and ranks, for example, Dell power instructions above the Samsung passage for a Samsung question.
- Download (command in [setup.md](setup.md#downloading-the-models)): `model.safetensors`, configuration and tokenizer files (471 MB) to `models/rerankers/mmarco-mMiniLMv2-L12-H384-v1`; weights SHA-256 `5daeca2481a76b5976a2bdc32f0a78532b6716da4f8cd3ff59460ef8d2f359b4`.
- Step 10 trial (2026-10-14, development set): with the file name in front of each chunk, reranking the 10 best hybrid hits raised complete@5 from 0.857 to 0.914 and MRR from 0.70 to 0.86, at 0.7 s per question on the CPU. Rejected alternatives: FlashRank's only multilingual model `ms-marco-MultiBERT-L-12` (worse ranking in both languages, saturated scores) and `BAAI/bge-reranker-v2-m3` (568M parameters, 7 s per question for 10 passages).

## Docling Models

- Downloaded explicitly with `docling-tools models download layout tableformer -o models/docling`; Docling then runs offline with `artifacts_path=models/docling`.
- OCR models are not used: the supported PDFs have a text layer and extraction runs with `do_ocr=False`.
