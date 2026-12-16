# Evaluation Questions

Test questions for the PDF question-answering pipeline, with verification status per case. Download the test
documents first (see [docs/test-documents.md](../docs/test-documents.md)).

## Files

| File | Content |
| --- | --- |
| `initial-questions.md`, `initial-questions-de.md` | Samsung Odyssey G5, Q01–Q10 (English, German) |
| `dell-questions.md`, `dell-questions-de.md` | Dell P3421W, D01–D08 (English, German) |
| `nuc-questions.md` | Intel NUC11PA Technical Product Specification, N01–N08 (English) |
| `dev-set.json` | All development cases in machine-readable form |
| `dev-set-assessments.json` | Answer verdicts for the development runs (see "Answer Scoring") |
| `held-out/bosch-questions.md`, `held-out/bosch-questions-de.md` | Bosch `KGN..`, B01–B10 (English, German) |
| `held-out/held-out-set.json` | The held-out cases in machine-readable form |
| `held-out/held-out-set-assessments.json` | Answer verdicts for the held-out runs (see "Held-out Comparison") |

The Markdown tables are the record the author verified against the PDFs. The JSON files hold the
same questions and expected answers plus, for each answer, the evidence it needs: groups of
passages (PDF page position and a short verbatim quote from the page's text layer), where every
group must be found and any passage in a group is enough. They also list distractor passages and
tags such as `table`, `multi_passage` or `extraction_loss`. The format is defined in
`src/docugraph/evaluation/dataset.py`.

When a question changes, change the Markdown table and the JSON file together.
`tests/test_evaluation_dataset.py` checks that both agree (IDs, question and answer texts,
referenced pages) and, when the PDFs are downloaded, that every quote is on its page and every
file has the expected hash.

## Held-out Set

The Bosch questions are reserved for the final evaluation. Do not
import the Bosch manual into the application, or use these questions or their results to
choose prompts, models or parameters. Their purpose is to show whether choices made on the
development documents carry over to a document from a different domain (household appliance
instead of computer hardware). They were run once, on 2026-12-14; see "Held-out Comparison
(2026-12-14)".

## Retrieval Metrics

Defined in `src/docugraph/evaluation/retrieval.py`.

**Mapping a retrieved chunk to a reference passage.** A chunk contains a passage when all three
hold:

1. the chunk belongs to the passage's document (evaluation document IDs are mapped to the IDs
   of the imported documents);
2. the chunk covers the passage's PDF page (a chunk spanning two pages covers both);
3. the quote occurs in the chunk's headings plus text, compared with only letters and digits
   kept after normalization. Reason: the quotes come from the pdfium text layer and the chunks
   from Docling, which differ in spacing and dashes (`65 W` vs. `65W`, en dash vs. hyphen).
   For a chunk that holds a table, a table row also counts if it contains the quote's words in
   order with at most three other words between neighbours. Reason: the chunker writes rows as
   `row header, column header = value`, which places the column header inside a quote such as
   `Operating 0°C to 40°C`.

Chunk IDs are not stored in the evaluation set, so the mapping survives changes to chunking.

**Per answerable case**, with the evidence groups of the case (every group needed, any passage of
a group enough) and the ranked retrieved chunks:

| Metric | Definition |
| --- | --- |
| rank of a group | 1-based rank of the first retrieved chunk that contains any passage of the group |
| recall@k | share of the case's groups with rank ≤ k |
| complete@k | 1 if every group has rank ≤ k, else 0 |
| reciprocal rank | 1 / rank of the first chunk that contains any evidence; 0 if none was retrieved |
| distractor rank | rank of the first chunk that contains a distractor passage (diagnostic only) |

Reported cutoffs are k = 1, 3 and 5; 5 is the number of chunks the question API retrieves for an answer. Summaries
are unweighted means over cases (MRR is the mean reciprocal rank). For single-group cases,
recall@k and complete@k are the same and equal the usual hit rate.

**Left out of the means:**

- Unanswerable cases have no evidence; their refusals are scored on the answer.
- A case with an evidence group that no chunk of the whole index contains is listed as an
  **extraction gap**: no search can find it, so it is not counted as a retrieval failure. On the
  development documents this holds only for Q07 and Q07-DE (Docling drops `113 °F)`), checked by
  an integration test on real Docling chunks. Q08 is tagged `extraction_loss` too, but its
  quoted text is still extracted and stays scorable.

**Limits of the mapping.** A match shows that a chunk contains the quoted text, not that the
chunk is the only or best place that answers the question. A quote under a section heading
(Q02: `PBP (Supported model: C34G5*T*)`) is contained in every chunk of that section. Because
of the punctuation-free comparison, a quote can also match across a word boundary; the page
condition keeps this rare. The table rule applies only to chunks with a table source.

## Answer Scoring

Defined in `src/docugraph/evaluation/scoring.py`. Each answer is scored on three things. The
first two are automatic; the third needs an assessment.

**1. Response and refusals (automatic).** The API status gives the response: `answered`,
`unverified` (no citation, or a citation of a source the model was not given) or `refused`
(any knowledge gap). A refusal is correct for an unanswerable case and a *false refusal* for an
answerable one. Any answer to an unanswerable case is an error (`answered_unanswerable`),
whatever it says, and needs no assessment.

**2. Source support (automatic, answerable cases that were answered).** With the passage mapping
above, applied to the chunks the answer cites:

| Support | Meaning |
| --- | --- |
| complete | every evidence group is contained in a cited chunk |
| partial | some groups are |
| none | no group is, or nothing is cited |

Two diagnostics come with it: *evidence in context* (every group was among the chunks given to
the model, so a wrong answer or refusal is a generation error, not a retrieval error) and
*cited distractor* (a cited chunk contains a distractor passage).

**3. Answer verdict (assessed, answerable cases that were answered).** The answer is compared
with the expected answer and the reference pages:

| Verdict | Rule |
| --- | --- |
| correct | Contains every essential fact of the expected answer (values with units, every required step or condition, the model or document restriction) and nothing that contradicts the document. Extra correct details, other wording, order and number formats (`697,3` vs. `697.3`) are fine. |
| partial | The core is right, but a required part is missing (for example the remedy, one of several values) or a wrong detail is added. An answer in a language other than the question's is at most partial. |
| wrong | The core fact is wrong or missing, it answers a different question, or it applies a value to the wrong model or document. |

If an answer is right by the document but the expected answer is not, the expected answer is
corrected in the verified tables (with the author) instead of scoring against it.

An assessment belongs to one dataset version, case and exact answer text (compared after
normalization). Its `dataset_sha256` must match the run's `eval_set_sha256`: the hash covers
questions, expected answers, evidence and pinned document versions. A changed dataset requires
new verdicts, even if some questions or answers are unchanged. This deliberately conservative
rule also treats formatting and verification-flag edits as a new version; finish verification
before recording the comparison baseline. One exception (the author, 2026-12-06): if a new version
changes only evidence references, the verdicts still hold, because they judge the answer text
against the question and expected answer. `uv run python -m docugraph.evaluation.carry_over
--old <previous dev-set.json>` checks that nothing else changed (documents, case IDs and order,
questions, expected answers, answerability, pairs, distractors, tags, verification flags) and
appends copies of the previous version's verdicts with the new hash and a note; the originals
stay for earlier runs. Support labels are computed when a run is made, so only new runs use the
changed evidence. The hash covers the file bytes as checked out; `.gitattributes` fixes CRLF
line endings for the evaluation JSON files, so every checkout (Windows, Linux, CI) gives the same
hashes. Take the previous version with `git cat-file --filters <commit>:evaluation/dev-set.json`,
which applies those line endings (`git show` does not). Each assessment
names its assessor: `author` is a manual assessment by the author; `claude-code` or `codex` is a model-based
judgment and is reported as such. Assessments are JSON lists of `dataset_sha256`, `case_id`,
`answer`, `verdict`, `assessor` and an optional `note`. Entries without a dataset hash can be
read for compatibility with old snapshots but are never reused. Different dataset versions
may assess the same case and answer differently without overwriting historical verdicts.

**Outcome per case** (one label, combining the three):

| Outcome | Case | Condition |
| --- | --- | --- |
| `correct_refusal` | unanswerable | refused |
| `answered_unanswerable` | unanswerable | answered or unverified |
| `extraction_gap` | answerable | evidence not in the index (see Retrieval Metrics); kept out of the rates |
| `false_refusal` | answerable | refused |
| `pending` | answerable | answered, no assessment yet |
| `correct` | answerable | verdict correct, status `answered` and complete source support |
| `correct_unsupported` | answerable | verdict correct, but unverified or citations without complete support: a user could not check it |
| `partial`, `wrong` | answerable | the verdict, whatever the sources |

Summary rates: correct refusals per unanswerable case, false refusals and `correct` per
answerable case without extraction gap, complete source support per answered answerable case,
and the number of manual and model-based assessments behind them.

Applied to the answers of an early trial (2026-10-04) as a check of the rubric:
Q02-EN "yes" citing the table of contents is `wrong` with support none; Q03-EN and Q05 without
the remedy are `partial`; Q08-EN with an added 165 Hz is `partial`; Q04-EN is a
`false_refusal`; Q07 is an `extraction_gap`.

## Runs

`uv run python -m docugraph.evaluation.run` (options in
[docs/evaluation.md](../docs/evaluation.md)) asks every case of a set and writes `runs/<run id>/run.json`, not versioned. Each
question searches all documents of the set in the case's language, as a user with every document
selected would; this is what the `cross_document` cases test. Answer verdicts come from
`<set>-assessments.json` next to the set (for example `dev-set-assessments.json`); answers without
a verdict are `pending`.

Cached imports must match `import-config.json` in the evaluation data folder. The manifest
records the chunk budget, embedding and keyword-vector configuration, hashes of local embedding/tokenizer and
Docling model files, import code and package versions, and the collection name. A mismatch or
an existing cache without a manifest stops the run before recovery, imports or questions.
Use a fresh data folder and collection together, as shown in
[docs/evaluation.md](../docs/evaluation.md#fresh-storage-after-import-changes); do not delete a
manifest to bypass the check. The manifest is created before the first import, so failed imports
and their retained extraction files are protected too. Only one evaluation importer may use a
storage location at a time. Query prefixes, context and answer settings do not change imports.

A run record holds:

| Part | Content |
| --- | --- |
| Run | ID, start and end time, total seconds, evaluation set file and its SHA-256, case filter, Git commit and whether tracked files had uncommitted changes |
| Configuration | retrieval method (dense or hybrid) and limit, hybrid candidates per search branch, search scope rule, embedding model, dimension, SHA-256 of its weights file and prefixes, chunk and context token budgets, answer model with the digest and runner (inference engine) of the model Ollama had loaded for the run, `num_ctx`, `num_predict`, temperature, seed, Qdrant collection, import-configuration SHA-256 (seed and import hash absent in historical runs), whether the answer model was freshly loaded before the cases |
| Environment | Python, operating system, versions of the main packages, Ollama and Qdrant (no host or user names) |
| Documents | per evaluation document: file, SHA-256, pages, imported document ID, import time and chunk count |
| Cases | question and searched documents; ranked retrieved chunks with document, PDF pages, whether given to the model and cited; status, knowledge gap and answer; seconds for the whole question, retrieval and generation, model load time, prompt and output tokens, truncation; retrieval metrics and answer score |
| Summaries | retrieval summary, score summary, invalid model replies (recorded, not scored) |

Service failures (Qdrant or Ollama unreachable) stop the run without a record, because a partial
run is not comparable.

**Fresh model start (since 2026-10-13).** After the imports and before the first question, the
command unloads the answer model and waits until Ollama reports it unloaded; the first question
loads it again (about 3 s). Reason: Ollama's `llama-server` reuses the computed state of earlier
prompts that share a prefix, so answers depended on the requests before a run. With Ollama 0.40.3
and the fixed seed, 10 to 21 of 44 answers changed between runs of the same configuration with
different preceding runs, while consecutive runs of one configuration and every pair of
fresh-start runs gave identical answers. Runs before this change (including the Step 8 baselines)
were not fresh starts; `answer_model_fresh_start` in the run record says which kind a run is.

Next to `run.json`, the command writes `cases.csv` with one row per case (outcome, verdict and
assessor, source support, evidence ranks, recall and complete at 1/3/5, cited pages, timings,
question, expected and given answer). The backend API and the evaluation view
(`src/docugraph/ui/evaluation.py`) read the stored runs and score them with the assessments file
as it is *now*, selecting only entries with the run's dataset hash, so verdicts added after a
run apply without asking the model again; retrieval
metrics do not depend on assessments. The `cases.csv` written by the command keeps the verdicts
of run time; download it again from the view for current ones. Records in an older format are
skipped by the view.

**Commits of the development history.** The repository was published with a fresh Git history.
A run record names the commit its code ran at, and the result sections below quote it.
Commits quoted in sections dated before 2026-12-16 belong to the unpublished development
history and cannot be checked out here; the dataset hashes, settings and versions those
sections name still describe the runs. Runs before 2026-12-08 also used an earlier build of the
answer model that can no longer be downloaded (see [Model Build Change](#model-build-change-2026-12-08)),
so they cannot be repeated exactly. Their run records are not versioned. The reference runs were
repeated from the published first commit; those records are in [runs/](runs/) (see
[Model Build Change](#model-build-change-2026-12-08) and
[Held-out Comparison](#held-out-comparison-2026-12-14)).

## Model Build Change (2026-12-08)

On 2026-12-08 the Ollama tag `qwen3.5:4b` pointed to a new build, and `ollama pull` replaced the
build used for every result below (Ollama digest `96f38c742e0a…`) with `d8b0f5e9760c…` (see
`docs/models.md`, "Build History"). The earlier build cannot be pulled again, so the default
pipeline was run again as the new reference. No held-out questions were used.

Run `20261208T181305Z-development`: default pipeline (hybrid e5, `mmarco-mMiniLMv2-L12-H384-v1`
reranking, adaptive answering), `--fresh-model-per-case`, dataset `d9db24b48c5a…`, commit
`9d12ecd` on a clean tree, Ollama 0.40.21, runner `llamacpp`, seed 42, same imports as Steps 10
and 11 (`data/hybrid/evaluation`). Compared with the Step 11 adaptive run
`20261206T175430Z-development`, which used the same settings with the earlier build.

**Published rerun (2026-12-16).** [`20261216T151351Z-development`](runs/20261216T151351Z-development/)
repeated this run from the published first commit `4ea9e5f` on a clean tree, with fresh imports
(collection `chunks-public`) and Ollama 0.40.22; everything else as above. All 44 answers, the
retrieved pages and the retrieval metrics are identical to the original run, so every answer
carries the confirmed verdict and the counts below hold for the published record.

| Measure | Earlier build (Step 11) | New build |
| --- | --- | --- |
| Correct with complete evidence-group support | 22 | 23 |
| Correct with incomplete evidence-group support | 1 | 1 |
| Partial | 11 | 10 |
| Wrong | 0 | 0 |
| False refusals | 1 | 1 |
| Correct refusals | 7 of 7 | 7 of 7 |
| Manual / model-based assessments | 34 / 0 | 34 / 0 |
| Recall@5 / MRR | 0.94 / 0.86 | 0.94 / 0.86 |

Retrieval is unchanged: the follow-up rewrites differ in wording but reach the same metrics. 29
of 44 answer texts are identical to the Step 11 run; 24 answers matched confirmed verdicts, and
Claude Code proposed verdicts for the 10 new ones by the rubric and the confirmed precedents. The
author confirmed all 10 manually on 2026-12-08 (assessor `author`; the notes keep the
proposals). Changed outcomes: Q05 (now gives the HDMI/DP remedy), D03 (now ends the program) and
N03 (S4/S5 instead of S4/S4) improve from partial to correct; D05 (the four-second hold from the
troubleshooting page p. 72, without the confirmation press of p. 50) and N02 (non-ECC not named)
drop from correct to partial. Both drops were flagged as borderline before confirmation.

The difference is one case in one run with one seed: the new build answers about as well as the
earlier one on this set, not better. Results in the sections below come from the earlier build.

## Held-out Comparison (2026-12-14)

The first and only use of the held-out set: the four pipeline variants of Steps 8 to 11 on the
20 Bosch cases (B01–B10 in English and German, two of them unanswerable). The run plan was
agreed with the author before the runs; nothing was changed or tuned on the results.

Each variant adds one component to the previous one: dense search with `multilingual-e5-small`;
hybrid search (dense + BM25, RRF); `mmarco-mMiniLMv2-L12-H384-v1` reranking of the 10 best hybrid
hits; adaptive answering with at most one follow-up search (the current default). Runs
`20261214T180030Z-held-out`, `20261214T180339Z-held-out`, `20261214T180518Z-held-out` and
`20261214T180721Z-held-out`, all with `--fresh-model-per-case`, dataset `6e9d0891a4ab…`,
commit `3acd5d6` on a clean tree, `qwen3.5:4b` build `d8b0f5e9760c…`, runner `llamacpp`,
seed 42, Ollama 0.40.21, Qdrant 1.19.1. The Bosch editions were imported once into separate
storage (`DOCUGRAPH_DATA_DIR=data/held-out`, `DOCUGRAPH_QDRANT_COLLECTION=chunks-held-out`);
the development storage was not used. No extraction gaps.

**Published reruns (2026-12-16).** [`20261216T152643Z-held-out`](runs/20261216T152643Z-held-out/)
(dense), [`20261216T152941Z-held-out`](runs/20261216T152941Z-held-out/) (hybrid),
[`20261216T153145Z-held-out`](runs/20261216T153145Z-held-out/) (+ reranking) and
[`20261216T153355Z-held-out`](runs/20261216T153355Z-held-out/) (+ adaptive) repeated the four runs
from the published first commit `4ea9e5f` on a clean tree, with a fresh import (collection
`chunks-public-held-out`) and Ollama 0.40.22; everything else as above. All 80 answers, the
retrieved pages and the retrieval metrics are identical to the original runs, so every answer
carries the confirmed verdict and the table below holds for the published records.

**Assessments.** Claude Code proposed verdicts for the 40 distinct answered texts. Codex
reviewed all 40 against the verified expected answers, the original reference pages and the
actual cited passages, and changed five B08/B08-DE verdicts from correct to partial: the
spare-parts periods are right, but those answers omit the European Economic Area condition of
the ten-year statement, a condition the rubric requires. The author confirmed all 40 manually
on 2026-12-14 (assessor `author`; the notes keep both proposals). Shorter answers that omit a
detail the question already fixes (B03's 0 °C, which is the cold storage compartment's
temperature) or that answer the requested duration without the pointer to country-specific
warranty details (B09) are correct. The verdicts and their notes are in
`held-out/held-out-set-assessments.json`; the review material (rendered reference pages and
source checks) is not published because it reproduces the copyrighted manual.

| Measure | Dense | Hybrid | + reranking | + adaptive |
| --- | --- | --- | --- | --- |
| Correct (all with complete source support) | 13 | 13 | 14 | 14 |
| Partial | 3 | 4 | 4 | 4 |
| Wrong | 1 | 0 | 0 | 0 |
| False refusals | 1 | 1 | 0 | 0 |
| Correct refusals | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| Manual / model-based assessments | 17 / 0 | 17 / 0 | 18 / 0 | 18 / 0 |
| Recall@1 / @5 | 0.67 / 0.89 | 0.64 / 0.92 | 0.94 / 0.97 | 0.94 / 0.97 |
| Complete@5 | 0.89 | 0.89 | 0.94 | 0.94 |
| MRR | 0.81 | 0.79 | 1.00 | 1.00 |

Differences between the variants:

- **Retrieval misses** cause every difference in correct answers. Dense missed the showroom-mode
  row for B04 (false refusal) and B04-DE (answered with the self-test of p. 25: wrong); hybrid
  missed the NoFrost passage for B07 (false refusal). With reranking, the top hit contained
  evidence in every answerable case (MRR 1.00); only B01's second passage (rank 3) and B01-DE's
  range passage (missing) were not first.
- **B01-DE** is correct with dense search only: hybrid and reranking ranked the p. 16 passage
  with the 2–8 °C range below the top five, so the answer gives only the recommended 4 °C.
- **Generation omissions** that no retrieval change fixes: B05-DE (all variants) states that
  operation below 5 °C can cause damage instead of that the appliance is not damaged down to
  5 °C; B08/B08-DE (all variants except English dense) omit the European Economic Area
  condition. B05 dense omits the 5 °C limit although the passage was in context.
- **Adaptive answering** gave the same 20 answers as reranking alone. The follow-up search ran
  only for the unanswerable B10/B10-DE, which stayed correct refusals (about 1.5–2 s more per
  case); no false refusal was left for it to recover.

Compared with the development set, the directions mostly carry over: reranking improved
retrieval and removed false refusals on both sets, and no variant answered an unanswerable
case. Hybrid search, which brought the largest gain on the development set (Step 9), made no
difference here: recall@5 rose from 0.89 to 0.92 but recall@1 fell from 0.67 to 0.64, and one
retrieval miss replaced another. Adaptive answering only helps after a false refusal, and the
reranked pipeline had none on this set.

Limits: 20 paired cases are 10 independent questions on one manual, with one seed per variant;
a difference of one or two cases is not meaningful. The development and held-out sets differ in
domain, size and language mix, so their rates are not directly comparable. Run times include
loading the answer model before every case, and the dense run also includes the import (about
1.5 min); reranking and adaptive took 106 s and 101 s for 20 cases.

## Step 11 Comparison (2026-12-06)

The default pipeline (hybrid e5 with `mmarco-mMiniLMv2-L12-H384-v1` reranking) without and with
adaptive answering (`DOCUGRAPH_ADAPTIVE_SEARCH`: at most one follow-up search after a knowledge
gap or unverified citations) on the same 44 development cases, dataset `d9db24b48c5a…`, commit
`dc37392`, Ollama 0.40.21, `qwen3.5:4b`, seed 42, both runs on a clean tree. No held-out
questions were used.

Dataset `d9db24b48c5a…` differs from `4453a5ca925b…` only in the evidence of Q02 and Q02-DE,
which now also accepts the PBP row of the Function Key Guide on p. 13 ("C34G5*T* model only")
besides p. 25 (the author, 2026-12-06). The verdicts were carried over with the `carry_over`
command (see "Answer verdicts" above).

Runs: `20261206T175004Z-development` (without) and `20261206T175430Z-development` (with
adaptive answering), both with `--fresh-model-per-case`. Without that option the adaptive
run's query rewrites changed the answer model's reused prompt state, and 10 answers changed
against the previous pipeline although their search results were identical
(`20261206T165811Z-development`). With a fresh model per case, all 34 single-pass answers are
identical in both runs, so every difference below comes from the follow-up. The same two runs
on the previous dataset version (`20261206T171929Z-development`, `20261206T172400Z-development`)
gave identical answers; only Q02-DE's support label changed with the added evidence.

**Assessments: Codex reviewed all 12 Claude Code proposals on 2026-12-07 and retained every
verdict; the author confirmed all 12 manually (2026-12-07).** The current-dataset entries now use
assessor `author`, so every verdict in this comparison is manual; the notes keep both agent
reviews. The 316 earlier entries, including the superseded dataset's
proposal copies, are unchanged; every original proposal note is preserved.
Ten are single-pass answers that are new because of the fresh model (identical in both runs, so
they do not change the difference); two are the answers the follow-up produced (Q02-DE, D07).

The review compared every answer with its verified expected answer, original PDF reference
pages and actual cited passages. Five PDF hashes were verified, 575 chunks reconstructed,
all 440 final-result and 490 per-pass chunk references checked, and seven reference pages
inspected visually. The 12 reviewed verdicts are seven correct and five partial. Q08 remains
partial because it adds a 165 Hz option for models limited to 144 Hz; N04 remains partial
because it gives the recovery file, folder, F4 option and delay but treats F4 as a normal boot
hotkey and omits the media restrictions. These judgments follow the author's confirmed precedents.
Q02-DE has complete support on the current dataset; the original note about missing support
describes the superseded dataset. N07 remains correct with incomplete evidence-group support.
Re-scoring both saved runs after review reproduced every count below. The verdicts and their
notes are in `dev-set-assessments.json`; the review material (review packets, source checks and
rendered pages) is not published because it reproduces the copyrighted manuals.

| Measure | Without | With adaptive answering |
| --- | --- | --- |
| Correct with complete evidence-group support | 20 | 22 |
| Correct with incomplete evidence-group support | 1 | 1 |
| Partial | 11 | 11 |
| Wrong | 0 | 0 |
| False refusals | 3 | 1 |
| Correct refusals | 7 of 7 | 7 of 7 |
| Manual / model-based assessments | 32 / 0 | 34 / 0 |
| Cases with a follow-up search | – | 10 |
| Additional time per follow-up (median, range) | – | 1.73 s (1.57–2.53 s) |
| Additional time per case without follow-up (median) | – | 0.02 s |

Ten cases took the follow-up: the seven unanswerable cases (all still refused after the second
pass) and the three false refusals of the pipeline without it. D07 (screws and weight without
stand) and Q02-DE ("only C34G5*T*", citing the p. 13 table) were answered correctly with
complete support; Q02 stayed a false refusal. The incomplete-support answer in both runs is N07.
The follow-up's second answer is final, so its retrieval replaces the first pass's in the
retrieval metrics (complete@5 0.943 with, 0.914 without; MRR 0.864 in both); these metrics are
therefore not a fair retrieval comparison, and the per-pass retrieved chunks are in the case
records. Case times in these runs include loading the model; the differences above compare the
same case in both runs, where loading happens once each.

The rewrite prompt can corrupt model numbers: D07's rewrite read "Dell P3421VESA" instead of
"P3421W", and the case was answered anyway. This is a small development set with paired
translations, one run per variant and one seed; it shows that the follow-up fixed two of three
false refusals here without new wrong answers, not a general improvement.

The author made adaptive answering the default on 2026-12-06, before Codex's review of the 12
proposals. Codex's review and the author's manual confirmation retained the counts.

## Step 10 Comparison (2026-12-05)

Hybrid e5 with and without `mmarco-mMiniLMv2-L12-H384-v1` reranking on the same 44 development
cases, dataset `4453a5ca925b…`, commit `c8933dc`. Both use Ollama 0.40.21 with the same
`qwen3.5:4b` digest (`96f38c742e0a…`, `llamacpp`), seed 42, `num_ctx` 8192, temperature 0.1,
top 5 final hits and 20 hybrid candidates per branch. Reranking scores the best 10 fused hits
on the CPU with the file name stem before each passage and a 512-token pair limit. Model
weights SHA-256: `5daeca2481a7…`. Imports are shared: `data/hybrid/evaluation`, collection
`chunks-hybrid-evaluation`, import manifest `01d7136a40dd…`. No held-out questions were used.

The reference runs are `20261205T164542Z-development` (hybrid) and
`20261205T164833Z-development` (reranking), both recorded with a clean tree and a fresh model
start. Hybrid repeat `20261205T165214Z-development` has identical answers and statuses; its
dirty flag records the then-uncommitted assessment proposals. The newer Ollama runtime changed
20 of 44 answer texts versus the Step 9 hybrid reference, so both variants were run again
instead of comparing a new reranking run with an old-runtime hybrid run.

**Assessments: reviewed by Codex, confirmed manually by the author (2026-12-06).** Codex checked all
37 new Claude Code proposals against the expected answers, original PDF reference pages and
actual cited passages, retaining every verdict and adding a reason to each assessment. The
five PDF hashes were verified, 575 chunks reconstructed and all 660 retrieved chunk
references across the three runs checked for document identity and PDF pages. Six source
pages were also inspected visually. All 131 earlier manual entries remain unchanged.
The author then confirmed all 37 verdicts, so the new entries have assessor `author` and every
verdict in this comparison is manual; the notes keep both agent reviews.

| Measure | Hybrid | Hybrid with reranking |
| --- | --- | --- |
| Recall@1 | 0.514 | 0.786 |
| Recall@5 | 0.871 | 0.929 |
| Complete@5 | 0.857 | 0.914 |
| MRR | 0.697 | 0.864 |
| Correct with complete evidence-group support | 21 | 20 |
| Correct with incomplete evidence-group support | 0 | 1 |
| Partial | 9 | 11 |
| Wrong | 2 | 0 |
| False refusals | 3 | 3 |
| Correct refusals | 7 of 7 | 7 of 7 |
| Complete cited evidence-group support | 27 of 32 | 29 of 32 |
| Manual / model-based assessments | 32 / 0 | 32 / 0 |
| Median total time per question | 1.27 s | 2.06 s |
| Median retrieval time, including reranking when enabled | 0.05 s | 0.81 s |

Answer and retrieval rates use 35 scorable answerable cases; Q07/Q07-DE remain extraction
gaps and are excluded. The 32 assessed answers per variant exclude the three false refusals.
The repeated hybrid run has the same scores and a median total time of 1.20 s.

The changed outcomes are:

| Case | Hybrid | With reranking |
| --- | --- | --- |
| Q04 | false refusal | partial |
| Q08 | correct | partial |
| Q08-DE | partial | correct |
| D02 | correct | partial |
| D03 | correct | partial |
| D07 | partial | false refusal |
| N02 | wrong | correct |
| N07 | wrong | correct with incomplete evidence-group support |

The N07 support label comes from the automatic passage-mapping rule: the cited page-7 chunks
identify H and Q kits, but the separate reference group on page 16 or 23 was not cited.
The correct verdict is scoped to the question's i7 variants. Neither the stored support
metric nor the original run records/CSVs were rewritten. Borderline judgments, including
D03's missing exit step, N02's omitted pin count and N04's recovery-menu wording, are
explained in `dev-set-assessments.json` alongside the preserved original proposals.

Reranking improves evidence ranking and reduces wrong answers in these runs, but does not
increase the count of correct answers and adds about 0.79 s to the median total time.
The author made reranking the default on 2026-12-06. This is a small
development set with paired translations, one reranking run and one seed; it does not
establish a general quality improvement. The held-out comparison remains reserved for Step 12.

## Step 9 Comparison (2026-10-13)

Dense and hybrid retrieval on the verified dataset `4453a5ca925b…`, Git commit `d1df2a8` without
uncommitted changes, every run a fresh model start (see "Runs"), `qwen3.5:4b` on Ollama 0.40.3
(same model digest as the baseline), seed 42, top 5 sources, hybrid with 20 candidates per
branch and RRF `k` 60. e5 runs use the storage `data/hybrid/evaluation` (collection
`chunks-hybrid-evaluation`); the BGE-M3 run uses separate storage (`data/bge-m3/evaluation`,
`chunks-bge-m3-evaluation`) with `models/embeddings/bge-m3` and empty prefixes. No held-out
questions were used.

| Run | Variant | R@1 | R@5 | complete@5 | MRR | correct | partial | wrong | false refusals | complete source support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `20261013T172942Z` | dense, e5 | 43 % | 73 % | 69 % | 0.60 | 15 | 8 | 7 | 5 | 20 of 30 |
| `20261013T172821Z` | hybrid, e5 | 51 % | 87 % | 86 % | 0.70 | **22** | 8 | 2 | 3 | 27 of 32 |
| `20261013T173101Z` | hybrid, BGE-M3 | **69 %** | **93 %** | **91 %** | **0.82** | 19 | 13 | **1** | **2** | 29 of 33 |

35 answerable cases without extraction gap (Q07, Q07-DE); all 7 unanswerable cases were refused
in every run. Retrieval metrics are automatic and reproduce the Step 9 trial for e5. The dense
run repeats the outcome counts of the Step 8 baseline (6 answer texts differ under the newer
Ollama version, with the same verdicts).

**Assessments (manually confirmed 2026-10-14).** Verdicts for answer texts already assessed for
this dataset are reused. Codex independently reviewed all 69 new answer texts proposed by Claude Code
against the pinned development PDFs, expected answers and recorded citations: 56 occur in the
three reference runs, and 13 occur only in older runs. Retained 63 verdicts and changed six;
all 69 initially named assessor `codex` as model-based reviews. The author then changed their
assessor to `author` and explicitly confirmed having personally reviewed and accepted all 69
verdicts. They are now **manual assessments**. The 62 existing manual assessments across
dataset versions were preserved exactly. Original Claude Code proposal counts were 15 / 24 / 20
correct; the table above uses the reviewed counts.
Behind the table: dense 30 manual, hybrid e5 32 manual, hybrid BGE-M3 33 manual; no model-based
assessments remain in these three runs.

| Reviewed answer | Previous verdict | Reviewed verdict | Reason |
| --- | --- | --- | --- |
| N03, hybrid e5, explicit release deadline but "S4/S4" | correct | partial | NUC p. 42 requires S4/S5; S5 is a missing starting condition. |
| Q08-DE, hybrid BGE-M3 | partial | correct | 2560 x 1440 at 144 Hz is right (Samsung pp. 36-37); p. 34 does list 586 MHz. The causal explanation is not established by the manual, but no contradiction was established under the current rubric. |
| N04, three new variants (both hybrids and one older-only answer) | correct | partial | Recovery file/path and F4 are right, but NUC pp. 41-42 require NTFS restrictions and describe the 20-second recovery delay with Esc cancellation; these are omitted. |
| N02, hybrid BGE-M3 | correct | partial | 64 GB and DDR4-3200 SO-DIMMs are right, but the required 260-pin, 1.2 V and non-ECC type details on NUC p. 15 are missing. |

Both wrong-weight D07 variants remain partial: M4 x 10 mm screws are right, while the second
requested fact, 6.7 kg, is wrong. The older N03 variant with "S4/S4" and no explicit release
deadline remains partial. D05's explicit instruction to repeat the unlock process remains
partial; Dell p. 50 requires one hold and confirmation. Review notes preserve the original
proposal and explain every retained or changed verdict. Saved runs and their original CSVs
were not rewritten; the evaluation view applies the current assessments when reading them.

**Where hybrid helps.** Hybrid e5 improves eight cases to correct (Q01, Q03, Q04-DE, Q05-DE,
Q08, Q08-DE, D07-DE, N01), and N04 changes from wrong to partial. In six of these nine cases
the evidence reaches the top 5 only with keyword search (Q01, Q04-DE, Q08-DE, D07-DE, N01,
N04); in the others it was already retrieved and the answer changed with the different set of
sources. N03 gets worse, from correct to partial; Q02 changes from a wrong answer to a false
refusal. BGE-M3 mostly moves evidence to rank 1, but gives fewer correct answers than hybrid
e5: four of its partials (Q04, Q05-DE, D02, D05) are generation differences with the evidence
at rank 1, for example D02 adding a temperature remark from the cited NUC specification.

**Time.** Median per question 1.25 s (dense), 1.37 s (hybrid e5), 1.55 s (hybrid BGE-M3);
retrieval 0.05 s, 0.06 s and 0.17 s. Import of the five development documents: 7.8 min with e5
(embedding 43 s) and 14.8 min with BGE-M3 (embedding 462 s); Docling extraction takes 422 s in
both.

**Decision (the author, 2026-10-13).** Hybrid with `multilingual-e5-small` becomes the default
(`DOCUGRAPH_RETRIEVAL_MODE=hybrid`). BGE-M3 stays a documented option: better ranking, but no
better answers on this set, twice the import time and 0.1 s more per question. Reranking
(Step 10) may change the ranking picture, so the comparison can be repeated there.

**Limits.** 35 answerable cases, the German ones translations of English ones; differences of
one or two cases are not meaningful. The answer counts also depend on the prompt cache state:
the same hybrid e5 configuration gave 21 correct in a run that followed a dense run and 22 in a
fresh start under the reviewed verdicts (original proposals: 22 and 24), so fresh-start runs
are the reference. Manual confirmation does not remove rubric judgment or the small-sample limits.

## Baseline (2026-10-08, verified dataset)

The reference for Steps 9–11. Run `20261008T130605Z-development`: all 44 development cases of
the fully verified dataset `4453a5ca925b…`, Git commit `86e8af6` without uncommitted changes,
59 s. Pipeline: dense retrieval (top 5, all documents of the question's language),
`multilingual-e5-small`, `qwen3.5:4b` on Ollama 0.40.1 (loaded model `96f38c742e0a…`, runner
`llamacpp`), `num_ctx` 8192, temperature 0.1, **seed 42**. Fresh evaluation storage
(`DOCUGRAPH_DATA_DIR=data/eval-v2`, `DOCUGRAPH_QDRANT_COLLECTION=chunks-v2`, import manifest
`203b430d6c02…`); later runs must use the same storage to reuse these imports.

**Repeatability.** Three runs of the same configuration: the first, started with a freshly
loaded model after the 8-minute import, differed from the other two in 6 answer texts; the
second and third were identical in all 44 answers. The baseline is the second run; the third
(`20261008T130738Z-development`) confirms it. For comparisons, use runs after a warm-up (a
second run, or any run that does not start with a model load), and treat a difference that
appears only in a first run with caution.

**Automatic results.** Answerable cases without extraction gap: 35 (21 English, 14 German);
extraction gaps: Q07, Q07-DE.

| Metric | All | English | German |
| --- | --- | --- | --- |
| recall@1 / @3 / @5 | 43 % / 67 % / 73 % | 40 % / 67 % / 71 % | 46 % / 68 % / 75 % |
| complete@1 / @3 / @5 | 37 % / 63 % / 69 % | 33 % / 62 % / 67 % | 43 % / 64 % / 71 % |
| MRR | 0.60 | 0.59 | 0.61 |
| Correct refusals (unanswerable) | 7 of 7 | 4 of 4 | 3 of 3 |
| False refusals | 5 of 35 | 2 of 21 | 3 of 14 |
| Complete source support (answered) | 20 of 30 | 11 of 19 | 9 of 11 |

Median time per question 1.3 s (retrieval 0.04 s, generation 1.2 s), at most 2.9 s.

**Assessed results.** 30 answer verdicts, all **manual**: proposed by Claude Code, independently
reviewed by Codex, then reviewed by the author on 2026-10-08, who kept all 30 (assessor `author`). Thirteen answers are word for
word the same as in the historical baseline, where the author reviewed them, but each was checked
again against this dataset's references and cited passages rather than inheriting that approval.

| Outcome (answerable, 35) | All | English | German | Samsung | Dell | NUC |
| --- | --- | --- | --- | --- | --- | --- |
| correct | 15 (43 %) | 9 | 6 | 4 of 14 | 8 of 14 | 3 of 7 |
| partial | 8 | 4 | 4 | 3 | 5 | 0 |
| wrong | 7 | 6 | 1 | 4 | 0 | 3 |
| false_refusal | 5 | 2 | 3 | 3 | 1 | 1 |

**Codex review evidence.** Checked the saved baseline answers against the verified dataset
`4453a5ca925b89c46d3671275204c91b44d60d8754b3ca78e435d58f53089fd7`, all five hash-verified PDFs,
their reference pages and the actual cited passages. Reconstructed 575 chunks from this run's
retained extractions using the recorded chunk settings and checked every retrieved ID/page in
the 44-case run. Added a review reason to each of the 30 entries, retaining Claude Code's
original notes separately. The 32 historical entries with assessor `author` are unchanged.

The full D04/D04-DE procedures now satisfy their revised questions. D05-DE remains `correct`:
it gives the four-second hold and confirmation; closing the pop-up is the result of that
confirmation, not a separate omitted action. N02 remains `wrong` because 32 GB is a module
capacity in the cited performance advice, not the 64 GB supported system maximum. N04 remains
`wrong`: the cited configuration menu assigns `[4]` to clearing the TPM, while recovery is
`[F4]`; the Power Button Menu requires a `.CAP` file in `\EFI\Intel`, not the quoted `.bio` file.

Re-scoring with the before/after assessment files gives identical metrics and outcome totals:
15 correct, eight partial, seven wrong, five false refusals, seven correct refusals and two
extraction gaps; 30 model-based assessments and zero manual for this run. The saved run/CSV
and dataset remain unchanged. No service, generation or UI rerun was needed for this review.

**Manual review (2026-10-08).** The author reviewed all 30 entries after Codex and kept every
verdict; they now name assessor `author`. The baseline therefore has **30 manual and no
model-based assessments**, with the outcome totals above unchanged.

**Where the errors come from** (the 20 `partial`, `wrong` and `false_refusal` cases):

- Retrieval, 11 cases (evidence not in the context): Q01, Q04, Q04-DE, Q08-DE, D06, D07,
  D06-DE, D07-DE, N01, N02, N04. Naming the product did not fix Q01: the English question about
  the Samsung Odyssey G5 still retrieved and answered with the Dell power procedure, while the
  German Q01-DE is now correct. Q04 and Q04-DE now refuse (historically: an HDMI-mode answer
  and an answer from the Dell guide).
- Generation, 9 cases (evidence in the context): Q02, Q02-DE, Q03, Q05, Q05-DE, Q08, D01-DE,
  D03-DE, N07. Model restrictions are ignored (Q02, N07 say "yes"), a related passage is
  preferred (Q03), remedies or later steps are left out (Q05, D03-DE).
- Two `wrong` answers would mislead a user: N04 tells the user to select option [4], which in
  that menu clears the TPM (encrypted data lost), and N02 states a 32 GB maximum (64 GB).

**Compared with the historical baseline:** not comparable as a pipeline result, because the
dataset (questions, D04 evidence), the storage and the seed changed. D04/D04-DE are now
`correct` with the complete procedure.

## Historical Baseline (2026-10-08, earlier dataset)

**Historical baseline, superseded question wording.** The numbers below describe the original
dataset `9db8641ccdd6bfa107356973ce0ff23f3c81b42d3d857fab37a220d6f0473f2c`
at commit `28bab90`, not the revised questions. Q01, Q03, Q04, Q05, Q07 and Q09 now name the
Samsung Odyssey G5 explicitly in both languages. Previously, some questions only named
"the monitor" while searching both Samsung and Dell, so selecting Dell cannot by itself be
treated as a retrieval failure. Keep these results as history, not as the comparator for a
future variant. The 32 verdicts are bound to the original dataset hash; they were reviewed by
Codex and then confirmed manually by the author on 2026-10-08 (see below).
After the author verifies the revised wording and German Dell texts, record a new baseline and
assess its answers. Existing run files remain unchanged and readable.

Run `20261008T072245Z-development`: all 44 development cases, Git commit `28bab90` without
uncommitted changes, 56 s in total. Pipeline: dense retrieval (top 5, all documents of the
question's language), `multilingual-e5-small`, `qwen3.5:4b` on Ollama 0.40.1 (loaded model
`96f38c742e0a…`, runner `llamacpp`, see `docs/models.md`), `num_ctx` 8192, temperature 0.1.
The record itself is in `runs/` (not versioned); the verdicts are in `dev-set-assessments.json`.

**Automatic results** (no assessment involved). Answerable cases without extraction gap: 35
(21 English, 14 German); extraction gaps: Q07, Q07-DE.

| Metric | All | English | German |
| --- | --- | --- | --- |
| recall@1 / @3 / @5 | 46 % / 64 % / 70 % | 40 % / 67 % / 71 % | 54 % / 61 % / 68 % |
| complete@1 / @3 / @5 | 40 % / 60 % / 66 % | 33 % / 62 % / 67 % | 50 % / 57 % / 64 % |
| MRR | 0.60 | 0.59 | 0.61 |
| Correct refusals (unanswerable) | 7 of 7 | 4 of 4 | 3 of 3 |
| False refusals | 3 of 35 | 1 of 21 | 2 of 14 |
| Complete source support (answered) | 19 of 32 | 11 of 20 | 8 of 12 |

Median time per question 1.2 s (retrieval 0.05 s, generation 1.2 s), at most 1.8 s; the
documents were already imported.

**Original assessed results.** The table below preserves Claude Code's original 32 proposed
verdicts, all **model-based**. The current assessments file holds the verdicts after Codex's
review and the author's manual review (below).

| Outcome (answerable, 35) | All | English | German | Samsung | Dell | NUC |
| --- | --- | --- | --- | --- | --- | --- |
| correct | 13 (37 %) | 8 | 5 | 3 of 14 | 7 of 14 | 3 of 7 |
| correct_unsupported | 1 | 0 | 1 | 0 | 1 | 0 |
| partial | 11 | 7 | 4 | 4 | 5 | 2 |
| wrong | 7 | 5 | 2 | 6 | 0 | 1 |
| false_refusal | 3 | 1 | 2 | 1 | 1 | 1 |

**Codex review (2026-10-08).** All 32 answers were checked against the original questions,
reference answers, hash-verified PDF pages and their actual cited chunks. The 575 chunks were
reconstructed from the retained extraction artifacts using the recorded chunk settings;
chunk counts, IDs and pages matched the saved run. No model generation or service rerun was
needed. Each entry now names assessor `codex` and includes a review reason, retaining any
original Claude Code note separately. These were still model-based judgments.

Thirty verdicts were retained. Two changed from `correct` to `partial`:

| Case | Reason | Reference (PDF page position) |
| --- | --- | --- |
| D01-DE | The answer makes inability to power up or charge categorical; the source says it may happen. The 65 W limit and drained-battery condition are right. | Dell German p. 32, also cited |
| D06-DE | HDCP 2.3 and the DP 1.2 specification of USB-C Alternate Mode are missing, consistently with the partial verdict for D06. Its cited pages support the named inputs but not the complete pinned reference. | Dell German p. 14; cited pp. 15-16 |

Re-scoring the same saved run now gives 12 `correct` (34 % of 35), zero
`correct_unsupported`, 13 `partial`, seven `wrong`, three `false_refusal`, seven
`correct_refusal` and two `extraction_gap`.
Retrieval metrics, source-support counts and recorded answers remain unchanged. The saved
`run.json` and original `cases.csv` remain unchanged; the API/view uses the reviewed verdicts.

**Manual review (2026-10-08).** The author reviewed all 32 entries after Codex and kept every
verdict; each now names assessor `author`, so the run has **32 manual assessments and none
model-based**. The outcome counts above are unchanged. The notes keep the agents' reasoning.

The other borderline cases were resolved as follows:

| Case | Retained verdict | Review reason |
| --- | --- | --- |
| Q04-DE | partial | Standby matches the power-saving cause, but the reference remedy is missing. The cited Dell p. 9 does not establish the Samsung symptom; automatic support remains none. |
| Q08-DE | wrong | The resolution is right, but 99.946 Hz is a signal mode on Samsung p. 37 rather than the requested maximum of 144 Hz on p. 36. |
| D04-DE | partial | The direction is right. The stored reference also requires the OSD procedure on Dell p. 30, which is missing. The question asks only which setting; resolve that question/reference scope mismatch before a future baseline rather than silently relaxing this historical rubric. |
| N05 | correct | The requested upper ambient temperature is correctly given as +35 degrees C (NUC p. 39). The answer promises neither full performance nor permission to exceed that limit; the reference caveats add context beyond the requested upper value. |

N04 remains `partial`, with a corrected review explanation: the answer's `.bio` filename
comes from a configuration-mode passage on NUC p. 36, while the Power Button Menu procedure
on p. 42 requires a matching `.CAP` file in `\EFI\Intel`. USB media/F4 are right, but preparation
and timing are missing. Review reasons for every case are in `dev-set-assessments.json`.

**Original error attribution** (the 21 original `partial`, `wrong` and `false_refusal` cases, using the
*evidence in context* diagnostic; D06-DE, `correct_unsupported`, is right but its evidence was not retrieved either):

- Missing reference evidence, 11 cases: the expected evidence never reached the model (Q01, Q01-DE, Q04, Q04-DE, Q08-DE,
  D06, D07, D07-DE, N01, N02, N04). With every same-language document in scope, Samsung
  questions that name no model retrieve Dell passages: Q01 and Q01-DE answer with the Dell power
  procedure, and Q04-DE's "standby" comes from the Dell guide. This count mixes retrieval
  failures with ambiguity in the original questions; it is not a clean attribution of errors.
- Generation, 10 cases: the evidence was in the context, but the answer is wrong, incomplete or a
  refusal (Q02, Q02-DE, Q03, Q05, Q05-DE, Q08, D03-DE, D04, D04-DE, N07). Typical: a model
  restriction is ignored (Q02, N07 answer "yes"), a related passage is preferred to the specific
  one (Q03), the remedy or procedure is left out (Q05, D04).

**Run-to-run variation.** The same configuration run twice within five minutes (the first run's
record named the wrong model digest and was discarded) gave identical retrieval but a different
answer text in 13 of 44 cases; temperature 0.1 without a fixed seed is not deterministic.
This shows answer-text variation, not its effect on verdicts: the discarded run cannot now be
rescored. Repeated runs are needed to estimate score variation; small differences should not
be claimed as improvements from these measurements alone (26 independent questions).

## Language Coverage

| Document | Domain | English | German | Pages aligned | Cases |
| --- | --- | --- | --- | --- | --- |
| Samsung Odyssey G5 manual | Monitor | 41 pages | 41 pages | Yes | Q01–Q10 in both languages |
| Dell P3421W User's Guide | Monitor | 75 pages | 77 pages | No (German +1 to +2) | D01–D08 in both languages |
| Intel NUC11PA Technical Product Specification | Mini PC | 45 pages | – | – | N01–N08, English only |
| Bosch `KGN..` manual (held-out) | Fridge-freezer | 28 pages | 28 pages | Yes | B01–B10 in both languages |

- Development: 44 cases, 26 English and 18 German. The German cases translate English cases
  (same pair ID), so the development set has **26 independent questions**, not 44.
- Held-out: 20 cases, 10 English and 10 German, i.e. 10 independent questions.
- Every question is asked in the language of the edition it refers to. There are no
  cross-language cases (for example a German question about the English-only NUC
  specification); the Step 4 trials showed that cross-language retrieval is weaker, so results
  apply to same-language questions only.
- German coverage is smaller: there is no German computer-specification document, and the NUC
  cases have no German counterpart.
- Text-layer differences matter per language: the German Dell and Bosch editions contain soft
  hyphens and word joiners inside words, and the German Dell edition separates some table
  headings from their values (see the notes in the German question files).

## Limitations

- 26 development questions are a small sample: differences of one or two cases between pipeline
  variants are not meaningful.
- Claude Code drafted the questions; Codex clarified twelve Samsung questions during review.
  The author verified every development case, including the revised wording (last on 2026-10-08).
  There is no second human annotator.
- Quotes come from the PDF text layer (pypdfium2). The pipeline extracts text with Docling,
  which can differ (for example the storage temperature in °F that Docling drops on Samsung
  PDF p. 34, tagged `extraction_loss`). The mapping rule above compensates for spacing,
  punctuation and table rows; 55 of the 57 development quotes and distractors map to a chunk.
- Printed page numbers equal PDF page positions in all documents except the roman-numbered
  front matter of the NUC specification, so the corpus barely tests that distinction.
- The historical baseline used an earlier dataset version: Q01, Q03, Q04, Q05, Q07 and Q09
  named no product, and D04 asked only *which* setting while its expected answer requires the
  procedure. Results of different dataset versions are not comparable.
