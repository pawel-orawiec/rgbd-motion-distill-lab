#!/usr/bin/env bash
# Package the committed tree (plus a GIT_COMMIT marker) for upload to a Colab VM.
# Usage: benchmarks/colab/bundle.sh OUT.tar.gz   (refuses to run with uncommitted changes)
set -euo pipefail
out="${1:?output path}"
if [[ -n "$(git status --porcelain)" ]]; then
  echo "uncommitted changes: commit first so artifacts carry a real git_commit" >&2
  exit 1
fi
tmp="$(mktemp -d)"
git archive --format=tar HEAD | tar -x -C "$tmp"
git rev-parse HEAD > "$tmp/GIT_COMMIT"
tar -czf "$out" -C "$tmp" .
rm -rf "$tmp"
echo "$out $(cat "$out" | wc -c) bytes @ $(git rev-parse --short HEAD)"
