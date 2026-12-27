#!/usr/bin/env bash
# Configure and build on Levante, in a git clone or in a copy made by scripts/sync.sh.
# Run on a login node: the first configure
# downloads CUTLASS, which needs internet access.
#
# Usage: scripts/build.sh [extra CMake arguments]
#   BUILD_DIR   build directory (default: build)
#   JOBS        parallel compile jobs (default: 4, because login nodes are shared)
set -eo pipefail   # no "-u": the module system reads unset variables
cd "$(dirname "$0")/.."
source env/levante.sh

BUILD_DIR="${BUILD_DIR:-build}"
rm -f "$BUILD_DIR/BUILD_VERSION"
cmake -S . -B "$BUILD_DIR" "$@"
cmake --build "$BUILD_DIR" -j "${JOBS:-4}"

# Remember which source version was built. Job scripts compare this with
# SOURCE_VERSION. It is written last, so a failed build is never marked current. In a
# copy without git, scripts/sync.sh has written SOURCE_VERSION.
if [ -e .git ]; then scripts/source_version.sh > SOURCE_VERSION; fi
if [ -f SOURCE_VERSION ]; then cp SOURCE_VERSION "$BUILD_DIR/BUILD_VERSION"; fi
