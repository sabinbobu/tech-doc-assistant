#!/bin/sh
# Assemble the files a Space needs into an empty directory. Uploads nothing.
# Usage: sh deploy/huggingface/prepare.sh <new-directory>
set -eu
dest=${1:?usage: prepare.sh <new-directory>}
if [ -e "$dest" ]; then
    echo "$dest already exists; choose a new path" >&2
    exit 1
fi
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
mkdir -p "$dest/scripts" "$dest/src"
cp "$repo/deploy/huggingface/Dockerfile" "$repo/deploy/huggingface/start.sh" \
    "$repo/deploy/huggingface/README.md" "$repo/pyproject.toml" "$repo/uv.lock" "$dest/"
cp "$repo/scripts/fetch_corpus.py" "$repo/scripts/reingest.py" "$dest/scripts/"
dest_abs=$(CDPATH= cd -- "$dest" && pwd)
# Sources only: no __pycache__ in the upload.
(cd "$repo/src" && find techdoc -name '*.py' | while read -r f; do
    mkdir -p "$dest_abs/src/$(dirname "$f")"
    cp "$f" "$dest_abs/src/$f"
done)
echo "Space files written to $dest"
