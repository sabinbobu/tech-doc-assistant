# Deploying the demo to a Hugging Face Docker Space

Nothing here has been deployed. Run these yourself.

## Decide first: are you allowed to show these documents?

No PDF and no index is committed or uploaded: the Space downloads each file from
its publisher at start. That avoids redistributing the files, but the app still
shows visitors passages of their text (the "Evidence" panel shows whole chunks),
and sends that text to OpenAI. Check the terms of Epson, MISRA, Infineon, Texas
Instruments and STMicroelectronics before making the Space public. MISRA is the
one I would check first: it is a standards body's copyrighted document. To drop
a document, remove its entry from `scripts/fetch_corpus.py` in the Space copy.
This is not legal advice and has not been checked.

## Set a spending limit first

The app's daily cap counts questions, not dollars, and its counter is lost when
the Space restarts or rebuilds. Create a separate OpenAI project with its own
key and a hard budget, and use that key here.

## Deploy

From the repository root, with `<user>` replaced by your Hugging Face username:

```bash
hf auth login
sh deploy/huggingface/prepare.sh ../techdoc-space
hf repos create <user>/tech-doc-assistant --type space --space-sdk docker --private
```

In the Space's **Settings > Variables and secrets**, add the secret
`OPENAI_API_KEY`. Then:

```bash
hf upload <user>/tech-doc-assistant ../techdoc-space . --type space
```

Each start downloads the corpus and embeds it (billed to your key) before the
page appears. Watch the Space's container logs.

Check the private Space answers a question with citations, then make it public:

```bash
hf repos settings <user>/tech-doc-assistant --type space --no-private
```

## Variables you can override in the Space settings

| Variable | Image default | Meaning |
|---|---|---|
| `DEMO_DAILY_QUESTION_LIMIT` | `50` | Questions per UTC day across all visitors; `0` removes the limit |
| `DEMO_MODE` | `true` | Disables PDF upload and hides error details |
| `LLM_PROVIDER` / `LLM_MODEL` | `openai` / `gpt-4o-mini` | Who writes the answer; other providers need their own key as a second secret |

Embeddings use `OPENAI_API_KEY`, or `OPENROUTER_API_KEY` when `EMBEDDING_PROVIDER=openrouter`.
