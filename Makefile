.PHONY: corpus index bench gate test lint

# Download the pinned benchmark PDFs (SHA-256 verified) into data/raw/.
corpus:
	uv run python scripts/fetch_corpus.py

# Rebuild the vector store from data/raw/. Needs OPENAI_API_KEY (embeddings).
index: corpus
	uv run python scripts/reingest.py --wipe

# Run the retrieval comparison on the current corpus (dev split). The README's
# n=36 table predates the larger corpus and no longer reproduces from here.
bench: index
	uv run python -m evaluation.compare

# Offline BM25 retrieval regression gate: no API key, no vector store.
gate:
	OPIK_TRACK_DISABLE=true uv run python -m evaluation.gate

test:
	OPIK_TRACK_DISABLE=true uv run pytest tests/ -q

lint:
	uv run ruff check src/ tests/ && uv run ruff format --check src/ tests/ && uv run mypy src/ --ignore-missing-imports
