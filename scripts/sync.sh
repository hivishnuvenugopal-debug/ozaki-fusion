#!/usr/bin/env bash
# Copy the working tree to Levante. Set OZGEMM_REMOTE in env/local.sh first.
#
# Files are only added or updated, never deleted, so build output and results
# on the remote side are safe. A file removed locally must be removed there by
# hand.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/local.sh

# The remote copy has no git history, so record which version it is.
scripts/source_version.sh > SOURCE_VERSION

# Raw results are created on the remote side and copied from there, so they are left
# out here. Only their description is copied, because a test reads it.
rsync -az --exclude='.git/' --exclude='build*/' \
  --include='/results/' --include='/results/README.md' --exclude='/results/*' \
  ./ "${OZGEMM_REMOTE:?set OZGEMM_REMOTE in env/local.sh}/"
echo "synced to $OZGEMM_REMOTE"
