# Docker Space image. Build context is the directory made by prepare.sh.
# No PDFs and no index are baked in: start.sh fetches and embeds them.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.13 /uv /usr/local/bin/uv

# Spaces run the container as uid 1000, which must own everything it writes.
RUN useradd --create-home --uid 1000 user
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
# Versions from the lock, except torch: the locked Linux wheel pulls gigabytes
# of CUDA libraries that a CPU Space cannot use.
RUN uv export --frozen --no-hashes --no-dev --no-emit-project --prune torch -o /tmp/requirements.txt \
    && uv pip install --system --no-cache torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --system --no-cache -r /tmp/requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY start.sh ./
# Editable, so settings.project_root resolves to /app.
RUN uv pip install --system --no-cache --no-deps -e . \
    && mkdir -p data/raw data/processed vectorstore \
    && chown -R user:user /app

USER user
ENV HOME=/home/user \
    OPIK_TRACK_DISABLE=true \
    OPIK_ANALYTICS_ENABLE=false \
    DEMO_MODE=true \
    DEMO_DAILY_QUESTION_LIMIT=50 \
    LLM_PROVIDER=openai \
    LLM_MODEL=gpt-4o-mini \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Fetch the reranker now so a cold start does not wait for the download.
RUN python -c "from techdoc.retrieval.rerank import warm_up; assert warm_up()"

EXPOSE 7860
CMD ["sh", "start.sh"]
