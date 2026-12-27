#!/usr/bin/env bash
# Print the version of the source tree: the commit, and "-dirty-<hash>" after it if there
# are uncommitted changes. Final results must not carry that mark. Needs a git repository.
#
# The hash covers the content of every source file, so two different sets of uncommitted
# edits get different versions. Files deleted but still tracked are skipped, which
# changes the hash as well. results/ does not count: benchmarks write there, and that
# must not make the program that wrote it look outdated.
set -euo pipefail
cd "$(dirname "$0")/.."

sources=(-- . ':(exclude)results')
version="$(git rev-parse HEAD)"
if [ -n "$(git status --porcelain "${sources[@]}")" ]; then
  content="$(git ls-files -z --cached --others --exclude-standard "${sources[@]}" |
    { xargs -0 sha256sum 2>/dev/null || true; } | sha256sum | cut -c1-12)"
  version="$version-dirty-$content"
fi
printf '%s\n' "$version"
