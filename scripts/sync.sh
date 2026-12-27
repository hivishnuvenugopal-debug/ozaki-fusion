#!/usr/bin/env bash
# Copy the working tree to Levante. Set OZGEMM_REMOTE in env/local.sh first.
#
# Files are only added or updated, never deleted, so build output and results
# on the remote side are safe. A file removed locally must be removed there by
# hand.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/local.sh

# The remote copy has no git history, so record which commit it came from.
# "-dirty-<hash>" marks uncommitted changes; final results must not carry it.
# The hash covers the content of every source file, so two different sets of
# uncommitted edits get different versions. Files deleted but still tracked are
# skipped, which changes the hash as well.
version="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain)" ]; then
  content="$(git ls-files -z --cached --others --exclude-standard |
    { xargs -0 sha256sum 2>/dev/null || true; } | sha256sum | cut -c1-12)"
  version="$version-dirty-$content"
fi
printf '%s\n' "$version" > SOURCE_VERSION

# Raw results are created on the remote side and copied from there, so they are left
# out here. Only their description is copied, because a test reads it.
rsync -az --exclude='.git/' --exclude='build*/' \
  --include='/results/' --include='/results/README.md' --exclude='/results/*' \
  ./ "${OZGEMM_REMOTE:?set OZGEMM_REMOTE in env/local.sh}/"
echo "synced to $OZGEMM_REMOTE"
