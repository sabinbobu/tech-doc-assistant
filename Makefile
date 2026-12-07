.PHONY: corpus index bench test lint

# Download the pinned benchmark PDFs (SHA-256 verified) into data/raw/.
corpus:
	uv run python scripts/fetch_corpus.py

# Rebuild the vector store from data/raw/. Needs OPENAI_API_KEY (embeddings).
index: corpus
	uv run python scripts/reingest.py --wipe

# Reproduce the README retrieval tables from a fresh clone.
bench: index
	uv run python -m evaluation.compare

test:
	OPIK_TRACK_DISABLE=true uv run pytest tests/ -q

lint:
	uv run ruff check src/ tests/ && uv run ruff format --check src/ tests/ && uv run mypy src/ --ignore-missing-imports
