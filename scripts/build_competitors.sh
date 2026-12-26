#!/usr/bin/env bash
# Fetch and build the two libraries that bench_compare measures against, at fixed
# versions, into third_party/ (not part of this repository). Run on a login node
# of Levante, because compute nodes may have no internet access. Takes about
# 20 minutes and 10 GB. Finished steps are skipped when run again.
#
# Afterwards: scripts/build.sh -DOZGEMM_COMPARE=ON
#   JOBS   parallel compile jobs (default: 4, because login nodes are shared)
set -eo pipefail   # no "-u": the module system reads unset variables
cd "$(dirname "$0")/.."
source env/levante.sh
mkdir -p third_party
cd third_party

# Clone a repository if needed and check out exactly one commit.
fetch() {  # directory, URL, commit
  [ -d "$1/.git" ] || git clone --quiet "$2" "$1"
  if [ "$(git -C "$1" rev-parse HEAD)" != "$3" ]; then
    git -C "$1" fetch --quiet origin
    git -C "$1" checkout --quiet "$3"
  fi
}
fetch GEMMul8 https://github.com/RIKEN-RCCS/GEMMul8.git \
  a94ac1c3d3b0d0e03d9613be2689a93a4c8c9239
fetch fp64-emu https://github.com/CharlesCNorton/fp64-emu.git \
  c5ec4af64f530d3dc3c7dd12281ebbec2fe98d29

# GEMMul8: only GEMM on INT8 products, only for the A100 (compute capability 8.0).
make -C GEMMul8 -j "${JOBS:-4}" BACKEND=cuda CUDA_PATH="$CUDA_HOME" GPU_ARCH=80 \
  OPS=gemm OZ2_BACKENDS=INT8

# fp64-emu is an extension of PyTorch, so it needs the PyTorch libraries. CMake
# compiles its kernels together with bench_compare. Ninja is only needed by the
# library's own benchmark scripts.
#
# The packages contain many thousands of small files. Creating them one by one on
# the parallel file system takes more than an hour. So install to the local disk
# of the login node first, then copy with 16 processes at once.
if [ ! -f torch-env/complete ]; then
  python3 -m venv --clear torch-env
  staging="$(mktemp -d)"
  trap 'rm -rf "$staging"' EXIT
  mkdir "$staging/tmp" "$staging/packages"
  TMPDIR="$staging/tmp" torch-env/bin/pip install --quiet --no-cache-dir \
    --target "$staging/packages" torch==2.16.0+cu132 numpy \
    --index-url https://download.pytorch.org/whl/cu132

  site="$(torch-env/bin/python -c 'import site; print(site.getsitepackages()[0])')"
  (
    cd "$staging/packages"
    find . -type d -print0 | (cd "$site" && xargs -0 mkdir -p)
    # -P keeps symbolic links, -p keeps the times that the compiled Python files
    # are checked against.
    find . ! -type d -print0 | xargs -0 -P 16 -n 50 cp -Pp --parents -t "$site"
  )
  # Only a few files, and a command line tool must be installed in the normal way
  # to end up in the bin directory of the environment.
  torch-env/bin/pip install --quiet --no-cache-dir ninja
  torch-env/bin/ninja --version
  torch-env/bin/python -c 'import torch; print("PyTorch", torch.__version__)'
  touch torch-env/complete
fi
