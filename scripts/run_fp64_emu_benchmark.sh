#!/usr/bin/env bash
# Run the benchmark that comes with fp64-emu, unchanged, to compare this GPU with
# the numbers its author published. Unlike bench_compare it is driven from Python,
# uses the cuBLAS of the PyTorch package, and draws its own random matrices.
#
# Needs scripts/build_competitors.sh. Run it as a job, from the project root:
#   sbatch slurm/bench.sbatch scripts/run_fp64_emu_benchmark.sh 8192
# Arguments: matrix sizes (default: 1024 to 16384)
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then set -- 1024 2048 4096 8192 16384; fi

# PyTorch compiles the kernels on first use. Keep the result in the project
# directory instead of the home directory, and compile only for the A100.
export TORCH_EXTENSIONS_DIR="$PWD/third_party/torch-env/extensions"
export TORCH_CUDA_ARCH_LIST=8.0
# The compile step looks for the "ninja" program of the environment.
export PATH="$PWD/third_party/torch-env/bin:$PATH"

# Let the library choose its path, as in the published runs.
unset FP64EMU_PATH
third_party/torch-env/bin/python third_party/fp64-emu/bench/card_bench.py "$@"
