#!/bin/sh
# Build the index on first start, then serve. A failure here must not stop the
# app: it then reports that no documents are indexed, and the logs say why.
if [ ! -f vectorstore/.built ]; then
    # A publisher releasing a new revision fails that one file's hash check;
    # index whatever did download.
    python scripts/fetch_corpus.py || echo "WARNING: some corpus files were not downloaded"
    if python scripts/reingest.py --wipe; then
        touch vectorstore/.built
    else
        echo "WARNING: index build failed (check OPENAI_API_KEY and its quota)"
    fi
fi
exec streamlit run src/techdoc/ui/app.py \
    --server.address=0.0.0.0 --server.port=7860 --server.headless=true \
    --client.showErrorDetails=none
