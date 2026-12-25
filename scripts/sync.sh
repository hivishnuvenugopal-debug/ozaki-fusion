#!/usr/bin/env bash
# Copy the working tree to Levante. Set OZGEMM_REMOTE in env/local.sh first.
#
# Files are only added or updated, never deleted, so build output and results
# on the remote side are safe. A file removed locally must be removed there by
# hand.
set -euo pipefail
cd "$(dirname "$0")/.."
source env/local.sh
rsync -az --exclude='.git/' --exclude='build*/' --exclude='results/' \
  ./ "${OZGEMM_REMOTE:?set OZGEMM_REMOTE in env/local.sh}/"
echo "synced to $OZGEMM_REMOTE"
