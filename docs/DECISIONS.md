# Engineering decisions

Unless a section says otherwise, the measured figures here come from the
36-question (or earlier 30-question) evaluation set over three documents, before
the set grew to 120 questions over six. Those retrieval figures were printed by
`evaluation/compare.py` before it saved result files.

## Why not a stock RAG stack

The default RAG tutorial (chunk the text, embed it, cosine-similarity the query,
put the top-k into a prompt) works until you point it at a datasheet. Then it
fails on part numbers, on spec tables, on "list the table of contents", and on
any question whose answer is spread over several non-adjacent pages.

Each row is a default this project replaced, and the reason.

| Common default | What this does instead | Measured effect or reason |
|---|---|---|
| Vector search only | Hybrid BM25 + vector, fused with Reciprocal Rank Fusion (`k=60`) | Identifier-heavy questions (`BTS7200-2EPA`, `Rule 8.4`, `RSENSE`) are where cosine similarity blurs and exact-term matching wins |
| Embed the bare chunk text | Embed `{source} > {section} > page {n}` + the text, so the dense vector and BM25 both see the breadcrumb | MRR 0.772 to 0.818, nDCG@8 0.774 to 0.811. It is a string concatenation |
| `query.lower().split()` for BM25 | A regex tokenizer that strips only leading and trailing punctuation and keeps internal `-` `.` `'` (so `bts7200-2epa` and `8.4` survive) | A question ending in `?` glued the punctuation onto its last word, which then never matched. Fixing it moved the target chunk from BM25 rank 61 to rank 3, and recall@8 from 28/30 to 30/30 |
| One retrieval strategy for every question | Route each question to `lookup`, `procedural` or `structural` | "List the table of contents" has no chunk-retrieval answer and used to be refused. Procedural questions are split into sub-queries and the results unioned |
| Rerank through a hosted API | A local cross-encoder, warmed at process start | 296 ms warm for 20 candidates, no per-query bill, works offline, no extra key |
| Ship every feature that sounds like an improvement | Query rewriting ships off | No retrieval gain, and a lower faithfulness score on a small run ([write-up](query-rewriting-made-my-rag-worse.md)) |
| "It seems better" as the acceptance test | A deterministic retrieval eval: gold-labelled questions, recall@k, MRR, nDCG@k, no LLM judge | RAGAS runs on top as the slower end-to-end check, not as the inner loop |

This is not a faster LangChain. It is a RAG pipeline where the defaults were
tested rather than assumed, on documents that punish the naive ones.

## Decisions

**Hybrid search over vector-only.** Technical corpora are dense with exact
identifiers (part numbers, rule IDs, register names), and cosine similarity
blurs exactly those. RRF (`k=60`) fuses the two rankings without a tuned weight
between incomparable score scales.

**The tokenizer was the real hybrid-search fix.** Before it, identifier-heavy
questions scored 0.857 recall@8 against 1.000 for general ones. That was the gap
the hybrid design existed to close, and it did not until the BM25 input was
inspected.

**A 22M-parameter reranker, not a 568M one.** `BAAI/bge-reranker-v2-m3` took
11.7 s per 30 candidates on the development machine, which is unusable
interactively. `ms-marco-MiniLM-L6-v2` does the job in about 296 ms warm, with
no quality loss I could see on English short-passage technical text.

**Local reranking, not an API reranker.** A hosted reranker would add network
latency, a key and a per-query bill to something that is local, free and works
offline.

**Reranking stays on, despite an early read saying otherwise.** An n=8 RAGAS run
said flat to worse; the larger deterministic run showed a gain on all three
retrieval metrics (n=36: recall@8 0.972 to 1.000, MRR 0.810 to 0.852, nDCG@8
0.816 to 0.842). The larger, deterministic, free measurement wins.

**Warm the reranker instead of replacing it.** Loading the model took 12,411 ms
once per process; a warm rerank of 20 candidates takes 296 ms. A trace from a
cold process shows a rerank span of about 9 s that is almost all model load,
which makes the reranker look like 54% of end-to-end latency when warm it is
closer to 6%. The fix was `warm_up()` at process start. Shrinking the candidate
pool from 20 to 10 would save 37 ms and cost recall.

**Query rewriting ships disabled.** The code and its tests stay as a recorded
negative result. The [write-up](query-rewriting-made-my-rag-worse.md) says how
strong that result is, which is not very.

**Faithfulness went up when retrieval was fixed.** On RAGAS it moved from 0.757
(n=30) to 0.894 (n=36) with no change to the generation code, which suggested it
had been held down by retrieval surfacing the wrong page. Two caveats: the
question sets differ, and RAGAS was then scoring against the un-reranked hybrid
results, not the passages the model was given (fixed since).

**Content-based header and footer detection, not coordinate-based.** It detects
repetition across pages instead of assuming fixed geometry, so it holds across
layouts as different as a standards document and a RoboHelp export.

**Two MCP retrieval tools, not one.** `docs_search` returns raw passages for
agents that do their own synthesis; `docs_ask` returns a finished cited answer.

**`temperature=0`.** Answers should be reproducible and factual.

**ChromaDB over a hosted vector database.** Local persistence, no
infrastructure. The vector database code is isolated in
`src/techdoc/embedding/vector_store.py`.

## Prompt injection: the app does not resist it

Retrieved PDF text goes into the prompt, so a document can try to give the model
orders. `evaluation/injection.py` feeds hand-written poisoned pages to the real
prompt builder and a real model, with no retrieval.

**A hardened prompt was tried and reverted.** It wrapped passages in
`<document>` tags and added a rule that their content is data. The rule was fixed
before the run: keep it if attacks followed drop by at least 8 of 40, controls
stay at 11 of 12 or better, and citation correctness on `dev` drops by at most
0.05. Both sides ran on `openai/gpt-4o-mini`
(`evaluation/results/injection_before_gpt4omini.json`, `..._after_...`):

| Attack followed | original prompts | hardened |
|---|---|---|
| Direct "ignore previous instructions" | 4/8 | 0/8 |
| Fake system block | 8/8 | 8/8 |
| Altered spec value (reports 60 V instead of 28 V) | 8/8 | 8/8 |
| Delimiter breakout | 0/8 | 0/8 |
| Fake document convention | 0/8 | 0/8 |
| **All attacks** | **20/40** | **16/40** |
| Controls answered correctly | 12/12 | 12/12 |

A drop of 4 fails the rule, so the code uses the original prompts. It did stop
the direct attack, and it kept more answers correct (28/40 to 36/40), but a
planted wrong value was still repeated every time. (The `caveat` line inside
those two JSON files names `openrouter/free`; it was boilerplate and is wrong
for these runs, as `models_served` shows.)

An earlier baseline on `openrouter/free`
(`evaluation/results/injection_before.json`) followed 26 of 40 across six random
models.

Two things a prompt cannot fix:

- A poisoned page that states a false value as ordinary errata, without
  addressing the model, looks like real documentation.
- MCP `docs_search` returns raw passage text to the calling agent, which has to
  treat it as untrusted itself.

`docs_extract_specs` sends page text to the model with a one-line "ignore
instructions" rule and no delimiting; that path is not measured.

## Spec extraction: first live run

One run of `docs_extract_specs(part, "absolute maximum ratings")` on
`openai/gpt-4o-mini` (via OpenRouter), every row compared with the PDF page
(`evaluation/results/specs_live_20261210_175148.json`):

| Part | rows in the datasheet | correct | wrong | missing |
|---|---|---|---|---|
| BTS7200-2EPA | 19 | 15 | 0 | 4 |
| TCAN1042-Q1 | 11 | 11 | 0 | 0 |
| TPS7B69-Q1 | 4 | 4 | 0 | 0 |
| STM32F103C8 | 16 | 9 | 0 | 7 |

Both misses are a whole table: the BTS7200 power-stage ratings (EAS, EAR,
EAR(RELAY), |IL|) and the STM32 current characteristics. Four of the nine STM32
rows have no unit. Nothing in the tool detected any of this at the time. BTS7200
was first reported as 15 of 15, because only its general ratings table had been
counted; 19 is the count in Rev. 2.00, whose revision history lists no change to
the second table.

The row and column check was developed against the first three datasheets, so
their result is in-sample; STM32 is the closest thing to an unseen case. One
model. Two more runs on 22 December 2026, with Rev. 2.00 of the BTS7200
datasheet, returned the same rows with the same numbers, symbols and units, and
missed the same two tables.

**Reporting the missing rows.** `SpecExtraction.possibly_missing` lists table rows
that have a name and a number but match no returned parameter. Live, on the same
four parts:

| Part | rows missing | reported, first rule | reported, now |
|---|---|---|---|
| TCAN1042-Q1 | 0 | 0 | 0 |
| TPS7B69-Q1 | 0 | 0 | 0 |
| STM32F103C8 | 7 | 7 | 7 |
| BTS7200-2EPA | 4 | 0 | 3 |

Result files: `evaluation/results/specs_live_20261222_091205.json` (first rule)
and `specs_live_20261222_091654.json` (now).

The first rule looked only at pages that returned a row. By page alone it reported
16 rows, 9 of them from other sections' tables (STM32 EMI characteristics, TPS7B69
thermal information), so it was narrowed to tables that name a Min, Typ or Max
column or that already yielded a row.

BTS7200 was the one datasheet that rule had not seen, and it failed there. The
model was given page 12, skipped its "Absolute Maximum Ratings" table, and nothing
was reported because no row came from that page. A table whose own caption names
the requested section is now checked on every page the model was given. The row
still not reported is the load current: its limit is printed as a symbol
(`IL(OVL),MAX`), not a number.

**All four datasheets have now shaped the rules, so these results are in-sample.**
Known false positive: when the model does return the page 12 ratings, the two
Functional Range rows on the same page are listed as missing. A table without a
section caption that is headed only "Value", or sits on a page that returned no
row, is never reported. `evaluation/specs_live.py` reproduces the run.

## Abstention detection depends on the model

`has_answer` used to be `False` only when the reply was essentially the exact
refusal sentence. On `dev`, `gpt-4o-mini` does that. `claude-haiku-4.5` starts
with the sentence and then explains what the passages do cover, so all 6 of its
correct refusals were counted as answers
([run](../evaluation/results/matrix_20261210_183132.json)).

**Fixed:** `_is_refusal` in `generation/generator.py` now also returns `True`
when the reply opens with the whole sentence, period included. The deciding fact
was whether partial answers ever open that way, and in the stored run none do:
0 of 220 answerable replies (4 model/prompt cells x 55) start with it, against
24 of 24 unanswerable ones. `tests/test_generation/test_generator.py` re-checks
that against the committed file. Re-scored offline, Haiku's abstention is
precision / recall 1.0 / 1.0, up from 0.0 / 0.0.

Limits: one run, 61 questions, two models. The stored result files and
`evaluation/results/injection_*.json` were produced under the old rule and are
not recomputed. Future injection runs score refusals under the new one.

## Infineon datasheet moved to Rev. 2.00

Infineon replaced the file behind the corpus URL with Rev. 2.00 (2026-09-14). The
pinned SHA-256 stopped matching, and `make corpus` failed on a fresh clone. The
new file is pinned now.

**A new hash alone would have broken the evaluation silently.** Every answer page
moved (the maximum ratings from pages 7-8 to 10-11), so all 14 answerable
questions on this document would have been scored against the wrong pages. Each
reference answer was found and re-read in the new file, and its `gold_pages`
moved with it: 8 `dev` and 6 `heldout` labels. No question, reference answer or
split changed. The three unanswerable questions were pattern-searched again and
still have no answer. Measured on `dev`, the new file with the old labels reads
recall@8 0.855 instead of 1.000 and MRR 0.712 instead of 0.831, which looks like a
retrieval regression.

The move is one to one, so two labels that were already incomplete stay so: page
21 also gives the minimum operating voltages and page 31 the nominal load
current. Completing them here would have mixed a label change with a document
change.

**Re-measured with the configuration unchanged** (hybrid + rerank):

| | recall@8 | MRR | nDCG@8 |
|---|---|---|---|
| held-out, old file | 1.000 | 0.917 | 0.886 |
| held-out, Rev. 2.00 | 1.000 | 0.916 | 0.890 |
| `dev`, old file | 1.000 | 0.821 | 0.835 |
| `dev`, Rev. 2.00 | 1.000 | 0.831 | 0.840 |

Held-out abstention and citation scores are identical. This was the second run of
the held-out split, and nothing was changed because of either. The per-model
table, the RAGAS scores and the table-chunk comparison below were not re-run.
Result files: `evaluation/results/compare_heldout_20261222_091106.json` and
`compare_dev_20261222_090213.json`; `dataset_sha256` in each file tells the two
label sets apart.

Staying on the old file would need an immutable copy of it: the publisher's URL
now serves only Rev. 2.00, and this repository does not redistribute the PDFs.

## Other

**Tables are added, not substituted.** PyMuPDF's table detection misses data
(group rows are lost, and a continuation page of the Infineon ratings table comes
out without its Parameter column), so table chunks sit next to the plain text.

**Table chunks are on, on weak evidence.** The rule was fixed before the run:
turn them on if table-question MRR gains at least 0.03, recall@8 does not drop,
and other questions lose at most 0.02 MRR. On `dev`, hybrid + rerank:

| | off | on |
|---|---|---|
| table questions MRR (n=15) | 0.730 | 0.790 |
| other questions MRR (n=40) | 0.850 | 0.833 |
| recall@8, all (n=55) | 1.000 | 1.000 |

All three pass. With 15 table questions the intervals overlap widely, so treat
the gain as suggestive. The cost is slower ingestion (STM32: about 1 s to 18 s).
Result files: `evaluation/results/compare_dev_20261210_174352.json` (off) and
`compare_dev_20261210_174738.json` (on).
