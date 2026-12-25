# Pinned toolchain for DKRZ Levante. Use with: source env/levante.sh
#
# This file is sourced, so it must not call "exit" or change shell options.

# Non-login shells (ssh commands, some batch jobs) do not define "module".
if ! command -v module >/dev/null 2>&1; then
  source /etc/profile
fi

# git is needed by CMake to fetch CUTLASS.
module load gcc/13.4.0-gcc-13.4.0 cmake/3.31.12-gcc-13.4.0 git/2.43.7-gcc-11.2.0

# Python with NumPy, for the exact reference and its tests. The system Python is
# too old (3.6).
module load python3/2025.01-gcc-13.3.0

# CUDA 13.3.0 is installed on Levante but has no module, so set it up by path.
export CUDA_HOME=/sw/spack-levante/cuda-13.3.0-mem3z7
export PATH="$CUDA_HOME/bin:$PATH"

# Make CMake use this compiler for host code as well as for nvcc.
export CC=gcc CXX=g++ CUDACXX="$CUDA_HOME/bin/nvcc" CUDAHOSTCXX=g++

if [ ! -x "$CUDACXX" ]; then
  echo "env/levante.sh: nvcc not found at $CUDACXX" >&2
fi
