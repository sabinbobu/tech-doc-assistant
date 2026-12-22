# Technical Documentation Assistant

Question answering over technical PDFs (datasheets, a safety standard, a printer
manual) with page-level citations: hybrid BM25 + vector search, a local
cross-encoder reranker, and an LLM from OpenAI, Anthropic or OpenRouter. Use it
from a Streamlit UI, an HTTP API, an MCP server or Python.

[![CI](https://github.com/sabinbobu/tech-doc-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/sabinbobu/tech-doc-assistant/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](LICENSE)

## What is measured

120 questions over 6 documents. The **held-out split** (59 questions retrieval
was never tuned on: 45 answerable, 14 unanswerable) was run once on the final
configuration, with `openai/gpt-4o-mini`, and once more, unchanged, after Infineon
replaced its datasheet. These are the second run's numbers.
[No metric moved by more than 0.01](docs/DECISIONS.md#infineon-datasheet-moved-to-rev-200).

| Retrieval, 45 answerable, mean [95% CI] | recall@8 | MRR | nDCG@8 |
|---|---|---|---|
| Hybrid search alone | 0.978 [0.933, 1.000] | 0.821 [0.729, 0.900] | 0.842 [0.772, 0.902] |
| **Hybrid + rerank (default)** | **1.000 [1.000, 1.000]** | **0.916 [0.840, 0.981]** | **0.890 [0.836, 0.934]** |
| Table questions only, n=25 | 1.000 [1.000, 1.000] | 0.876 [0.753, 0.970] | 0.863 [0.778, 0.933] |

| Answers, held-out | |
|---|---|
| Abstention precision / recall / F1 (14 unanswerable) | 1.000 / 1.000 / 1.000 |
| Citation correctness (45 cited answers) | 0.972 [0.922, 1.000] |

[Raw output](evaluation/results/compare_heldout_20261222_091106.json). Read the perfect scores with caution: the questions were
written from the source pages, which flatters retrieval, and the citation check
is lenient (cited pages against the retrieved chunks only).

| By model, 61 `dev` questions | citation correctness | overlap with reference answer | cost per question | p50 / p95 |
|---|---|---|---|---|
| `gpt-4o-mini` | 1.00 (n=55) | 0.68 | $0.0004 | 1.95 s / 4.15 s |
| `claude-haiku-4.5` | 0.99 (n=58) | 0.75 | $0.0036 | 1.75 s / 3.33 s |

Both through OpenRouter, lookup prompt ([raw output](evaluation/results/matrix_20261210_183132.json)). This table and
the RAGAS scores below predate the new datasheet and were not re-run. The overlap
column counts shared words; it is not a correctness score. Haiku refused all 6
unanswerable questions but adds an explanation after the refusal sentence. The app
treats a reply that opens with that whole sentence as a refusal (`has_answer=False`);
the stored run's abstention fields predate this and still show Haiku at 0.0.
Re-scoring its stored replies with the current rule gives 6 of 6 refused and none
of 110 answerable replies refused, checked by a test.

**Prompt injection: the app does not resist it.** On `openai/gpt-4o-mini` the
model followed an instruction planted in a document in **20 of 40** attack
trials, and repeated a planted wrong voltage every time. A hardened prompt only
reached 16 of 40 and was not kept. Do not point this at untrusted PDFs and trust
the answers. [Details](docs/DECISIONS.md#prompt-injection-the-app-does-not-resist-it).

## Run it

Needs [uv](https://docs.astral.sh/uv/) and an `OPENAI_API_KEY` with credit
(or set `EMBEDDING_PROVIDER=openrouter` and use an OpenRouter key with credit).

```bash
git clone https://github.com/sabinbobu/tech-doc-assistant.git
cd tech-doc-assistant
uv sync --extra dev
cp .env.example .env                          # add your OPENAI_API_KEY
make index                                    # download the 6 PDFs, build the index
uv run streamlit run src/techdoc/ui/app.py    # http://localhost:8501
```

Or `docker compose up --build` with the same `.env`.

The PDFs are not in this repository. `make corpus` (run by `make index`)
downloads each from its publisher (Epson, MISRA, Infineon, Texas Instruments,
STMicroelectronics) and checks a pinned SHA-256, so a new revision fails the
download instead of silently shifting results. For your own documents, copy PDFs
into `data/raw/` and run `uv run python scripts/reingest.py --wipe`. Re-ingesting
a file under the same name replaces its chunks, including trailing ones a shorter
revision no longer has. `--wipe` is for removing documents you deleted from
`data/raw/`.

More: [engineering decisions](docs/DECISIONS.md) ·
[query rewriting write-up](docs/query-rewriting-made-my-rag-worse.md) ·
[deploying the demo](deploy/huggingface/DEPLOY.md)

## Evaluation

| Command | What it does | Needs |
|---|---|---|
| `make gate` | BM25 recall on a small committed fixture corpus; fails below the threshold. Runs in CI. Covers the tokenizer and keyword search only | nothing |
| `uv run python -m evaluation.compare` | recall@8, MRR, nDCG@8 with 95% bootstrap CIs per pipeline stage, answerable questions, `dev` split | index, OpenAI key |
| `uv run python -m evaluation.compare --split heldout` | The same on the held-out split (`dev`, `heldout` or `all`). Do not tune against it | index, OpenAI key |
| `uv run python -m evaluation.compare --answers` | Also generates answers and scores abstention and citation correctness | LLM calls |
| `uv run python -m evaluation.matrix --contexts /path/outside/git/contexts.json` | Model x prompt table: citation correctness, abstention, cost, latency. `--models provider:model ...`, `--limit N` | index once, LLM calls |
| `uv run python evaluation/evaluate.py` | RAGAS on answerable `dev` questions; `--split` to change | `uv sync --extra dev --extra eval`, OpenAI key |
| `uv run python -m evaluation.injection --label <name>` | Prompt-injection trials | LLM calls |

The set is in `evaluation/dataset.py`: 120 questions (61 `dev`, 59 `heldout`), 20
of them unanswerable, each answerable one labelled with its document and pages.

Notes before reading any number:

- The matrix scores quality without a judge model; its ground-truth overlap is a
  word-overlap proxy, not correctness. It makes (models x prompts x questions)
  calls, so use `--limit` on a free tier.
- Citation correctness is lenient: it checks cited pages against the retrieved
  chunks only.
- `make bench` runs the `dev` split. The held-out numbers above come from
  `--split heldout --answers`.
- Every run writes a JSON file to `evaluation/results/` with the git commit,
  model and dataset hash.

### End-to-end scores

RAGAS on the 55 answerable `dev` questions, `gpt-4o-mini` as model and judge
([raw output](evaluation/results/eval_results_20261210_184928.json)): faithfulness **0.930**, answer relevancy **0.870**,
context precision **0.834** (50 of 55 scored; five judge calls failed).

Scores published before December 2026 were computed against un-reranked search
results rather than the passages the model was given. They are not comparable.

### Latency

Intel Mac, CPU torch, from Opik traces:

| Operation | Time |
|---|---|
| Reranker model load, once per process | 12,411 ms |
| Rerank 20 candidates, warm | 296 ms |
| Rerank 10 candidates, warm | 259 ms |
| Rerank after about 12 s idle | 1,386 ms |

## Interfaces

### Streamlit UI

Upload PDFs, limit the search to chosen documents, and see the routing mode and
source passages with rerank scores for each answer.

For a public instance:

- `DEMO_MODE=true` removes PDF upload and hides error details.
- `DEMO_DAILY_QUESTION_LIMIT=N` allows N questions per UTC day across all
  visitors (`0`, the default, is no limit). The count survives app restarts, not
  a rebuilt container, and counts questions rather than money.

### HTTP API

```bash
uv run python -m techdoc.api.app      # 127.0.0.1:8000; --host, --port
curl -N http://127.0.0.1:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is a deviation in MISRA compliance?"}'
curl http://127.0.0.1:8000/search -H 'content-type: application/json' \
  -d '{"query": "absolute maximum VS rating", "top_k": 3}'
```

`/ask` streams Server-Sent Events: `token`, then `done` with sources, or `error`.
`/search` returns reranked passages with no LLM call. Errors carry a type
(`rate_limited`, `provider_error`, `internal_error`) and a generic message;
details go to the server log. There is **no authentication and no question
limit**, so keep it on localhost.

### MCP server

| Tool | Does | LLM call |
|---|---|---|
| `docs_status` | Index readiness and chunk count | no |
| `docs_search` | Reranked raw passages. This is untrusted document text, passed to the calling agent as is | no |
| `docs_ask` | Cited answer | yes |
| `docs_extract_specs` | A datasheet spec table as JSON with page citations | yes |

```json
{
  "mcpServers": {
    "tech-docs": {
      "command": "uv",
      "args": ["run", "--directory", "/absolute/path/to/tech-doc-assistant",
               "python", "src/techdoc/mcp_server/server.py"],
      "env": { "OPENAI_API_KEY": "sk-..." }
    }
  }
}
```

`docs_extract_specs(part, section)` returns values as printed, or an error code
and no values. Its limits:

- **Rows can be missing.** Three runs on `gpt-4o-mini` over the absolute maximum
  ratings of four parts returned the same rows. Checked by hand: no wrong values;
  TCAN1042 11/11 and TPS7B69 4/4, but a whole table was skipped on the other two.
  BTS7200 returned 15 of 19 rows (none of the power-stage ratings) and STM32F103
  9 of 16 (none of the current ratings), 4 of those 9 without a unit
  ([output](evaluation/results/specs_live_20261222_091654.json)). The result's
  `possibly_missing` lists 10 of those 11 missing rows; see the completeness
  bullet below.
- Each number, with its sign, and each unit is checked to appear somewhere on
  its cited page. That catches invented values, dropped minus signs and units the
  page never uses.
- In a parameter marked `"verification": "row"`, each value is also exactly one
  cell of that symbol's table row, in its own Min/Typ/Max column where the header
  names one. Where the header names none (a single "Value" column, say), the
  columns are not checked: a swapped min and max, or a maximum reported as a
  minimum, still reads `"row"`. `"page"` means the row or cell could not be
  established (repeated symbol, merged or fused cells, a range or expression,
  footnote markers on the symbol, no ruled table, the symbol printed outside the
  extracted tables), and **a value taken from the wrong row or column is not
  detected**.
- Units and conditions are never checked per row. Verify safety-relevant limits
  against the page.
- Completeness is only hinted at. `possibly_missing` lists ruled-table rows that
  have a name and a number but match no returned parameter. It checks every table
  captioned with the requested section and, on pages that returned a row, also
  tables that name a Min, Typ or Max column or already yielded a row. It is a
  prompt to check the page: it can list rows of another section, and **an empty
  list does not mean the table is complete**. Still silent: a page that retrieval
  missed, a table that PyMuPDF does not detect, a limit printed as a symbol, and a
  table without that caption that is headed only "Value" or sits on a page that
  returned no row.
- The part is matched against filenames only, with its suffix: `BTS7200` and
  `TCAN1042` are `unknown_part`.

### Python

```python
from techdoc.generation.generator import generate_answer

answer = generate_answer("What are the four protection functions?")
answer.answer       # text with [Source: file, page N] markers
answer.has_answer   # False when the model says the documents do not cover it
answer.mode         # "lookup" | "procedural" | "structural"
answer.sources      # retrieved passages; empty for structural answers
```

`techdoc.embedding.vector_store.query_collection(query, n_results=8,
source_filenames=None)` is hybrid search alone. Long-lived processes should call
`techdoc.retrieval.rerank.warm_up()` at start.

## How it works

```
query ─► route ─┬─ lookup ──────────────► BM25 + vector ─► rerank ─► LLM + citations
                ├─ procedural (split) ──► (RRF, k=60)      20 → 8
                └─ structural ──────────► PDF outline, no retrieval, no LLM

PDF ─► PyMuPDF ─► strip repeated headers/footers ─► chunk 1000/200 ─► embed ─► ChromaDB
                                                                      with "source > section > page"
```

Optional stages fall back and log instead of failing: a broken router means
`lookup`, a missing reranker means hybrid order. A failed generation call raises;
there is no silent switch of provider.

**Table extraction** (`TABLE_EXTRACTION_ENABLED`, **on**) adds detected tables
as extra markdown chunks next to the plain text. The measured gain on table
questions is small and noisy ([numbers](docs/DECISIONS.md)), detection misses
some rows and columns, and ingestion is slower.

| Package under `src/techdoc/` | Contents |
|---|---|
| `ingestion/`, `chunking/` | PDF text, outline, tables, cleaning, splitting |
| `embedding/` | ChromaDB, BM25, rank fusion |
| `retrieval/` | routing, reranking, outline answers, query rewriting (off) |
| `generation/` | prompts, provider client, answer pipeline |
| `extraction/` | spec table extraction |
| `api/`, `mcp_server/`, `ui/` | the interfaces |

## Configuration

Set in the environment or `.env`; defaults and the reasons for them are in
`src/techdoc/config.py`.

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | required unless both providers are elsewhere | Embeddings by default |
| `EMBEDDING_PROVIDER` | `openai` | `openrouter` embeds with the same model through OpenRouter |
| `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY` | | For those providers |
| `LLM_PROVIDER` / `LLM_MODEL` | `openai` / `gpt-4o-mini` | `openrouter/free` picks a random free model per call, so it is not reproducible |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | characters |
| `RETRIEVAL_TOP_K` / `RETRIEVAL_CANDIDATE_K` | `8` / `20` | |
| `RERANKING_ENABLED` | `true` | `cross-encoder/ms-marco-MiniLM-L6-v2`, local |
| `QUERY_PLANNING_ENABLED` | `true` | question routing |
| `QUERY_REWRITE_ENABLED` | `false` | [why](docs/query-rewriting-made-my-rag-worse.md) |
| `TABLE_EXTRACTION_ENABLED` | `true` | re-ingest after changing |
| `DEMO_MODE` / `DEMO_DAILY_QUESTION_LIMIT` | `false` / `0` | public instances |
| `OPIK_TRACK_DISABLE` | unset | `true` turns tracing off; credentials come from `~/.opik.config` |

## Testing

```bash
make test    # mocked: no API keys, no cost
make lint    # ruff check, ruff format --check, mypy on src/
make gate
```

CI runs these on Ubuntu from the committed `uv.lock`.

## Limitations

- Most numbers come from a single run, all on one set of six English documents.
- `has_answer` is `False` for a reply that opens with the exact refusal sentence.
  A model that opens with it and then answers anyway would be reported as a
  refusal; none of the 220 answerable replies in the stored matrix run did.
- The held-out questions were written from the source pages, so their wording
  leans toward the documents' own vocabulary, and some share pages with `dev`
  questions. Expect keyword search to look better than it would with real users.
- Unanswerable questions were checked by pattern search, not by reading every page.
- Prompt injection: see above.
- Single machine, local ChromaDB, no authentication, no multi-tenancy.
- Python 3.11 and `numpy<2` are pinned because `torch` has no Intel macOS wheel
  past 2.2.2.

## License

MIT, see [LICENSE](LICENSE). The documents belong to their publishers.
