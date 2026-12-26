# FP64 matrix multiplication on INT8 Tensor Cores

A study of when kernel fusion pays off for Ozaki-II DGEMM emulation on NVIDIA
A100. **Work in progress:** the emulated DGEMM works with three backends for the
INT8 products: cuBLAS, a CUTLASS kernel, and the same CUTLASS kernel with the modular
reduction fused into it. All three match an exact reference bit for bit. Fusion
saves 5 to 24% of the total time for square matrices, and up to 48%
for short inner dimensions.

See [docs/PLAN.md](docs/PLAN.md) for the question, method and earlier work, and
[docs/TASKS.md](docs/TASKS.md) for progress.

## Results so far

![Time of each phase relative to native DGEMM](docs/figures/phases.svg)

Throughput in TFLOPS of the three backends with 16 moduli on an A100-SXM4-80GB,
uniform random matrices:

| m = n | k | Native DGEMM | `cublas` | `unfused` | `fused` | Time saved by fusion alone |
|---|---|---|---|---|---|---|
| 1024 | 1024 | 15.3 | 7.4 | 7.8 | 10.2 | 24% |
| 2048 | 2048 | 17.8 | 14.0 | 15.1 | 18.8 | 20% |
| 4096 | 4096 | 18.4 | 19.1 | 21.6 | 25.0 | 14% |
| 8192 | 8192 | 18.7 | 22.3 | 26.7 | 29.2 | 8% |
| 16384 | 16384 | 18.8 | 23.7 | 29.7 | 31.1 | 5% |
| 8192 | 256 | 16.8 | 4.2 | 4.4 | 8.5 | 48% |
| 8192 | 1024 | 18.7 | 11.9 | 12.6 | 19.2 | 35% |
| 8192 | 4096 | 18.7 | 20.3 | 23.1 | 27.0 | 15% |

The last column compares `fused` with `unfused`, which differ in nothing else. The
rest of the gain over `cublas` comes from a faster multiply loop. All three compute the
products of all moduli in one kernel launch. How well the saving was predicted
beforehand is in [docs/PREDICTION.md](docs/PREDICTION.md).

Compared with two other Ozaki-II libraries on the same GPU and the same matrices,
16 moduli, m = n = k. Bold: fastest emulation.

| n | Native DGEMM | This library, `fused` | GEMMul8 | fp64-emu |
|---|---|---|---|---|
| 1024 | 15.5 | **10.2** | 8.2 | 4.8 |
| 2048 | 17.9 | **18.9** | 14.5 | 10.6 |
| 4096 | 18.7 | **25.2** | 19.7 | 16.8 |
| 8192 | 19.1 | **29.4** | 22.7 | 21.2 |
| 16384 | 19.1 | **31.4** | 23.4 | 23.1 |

All three have the same error. For fp64-emu one input was transposed beforehand, as
in its published numbers. Settings and details:
[results/README.md](results/README.md).

Fewer moduli are faster and less accurate. With the fused backend, m = n = k:

| n | Native DGEMM | 14 moduli | 15 moduli | 16 moduli |
|---|---|---|---|---|
| 1024 | 15.3 | 11.1 | 10.8 | 10.2 |
| 2048 | 17.8 | 20.6 | 19.7 | 18.8 |
| 4096 | 18.4 | 28.0 | 26.4 | 25.0 |
| 8192 | 18.7 | 33.1 | 31.0 | 29.2 |
| 16384 | 18.8 | 35.4 | 33.2 | 31.1 |

16 moduli keep about 55 bits per entry at n = 16384, 14 keep about 47. For these
shapes, the `fused` backend is faster than native DGEMM from n = 2048 on, but not at
n = 1024. Accuracy depends on how widely the exponents are spread; a full study follows.

## Use

```cpp
#include "ozgemm/dgemm.h"

ozgemm::Dgemm gemm;        // keeps its workspace between calls
ozgemm::Options options;   // 16 moduli and cuBLAS by default
options.backend = ozgemm::Backend::kFused;  // or kCublas, kUnfused
// C = alpha * A * B + beta * C, column-major matrices in GPU memory
ozgemm::Status status = gemm.run(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, options);
```

Limits: no transposed inputs, one GPU, k at most 131071. Inputs with NaN or Inf are
passed on to native DGEMM. At n = 16384 the workspace takes about 13 GB with `fused` and
30 GB with the other two backends. `options.single_launch = false` reduces the 30 GB to
14 GB, but is slower for small matrices.

## Toolchain

| Component | Pinned version | Where it is set |
|---|---|---|
| CUDA (nvcc, cuBLAS) | 13.3.0 | `env/levante.sh`, checked in `CMakeLists.txt` |
| CUTLASS | 4.9.0, commit `0383f97e` | `cmake/Cutlass.cmake` |
| GCC | 13.4.0 | `env/levante.sh` |
| CMake | 3.31.12 | `env/levante.sh` |

Tested with driver 580.196.11 on an A100-SXM4-40GB.

## Build on Levante

```bash
cp env/local.sh.example env/local.sh   # then set your path and Slurm account
scripts/sync.sh                        # copy the source tree to Levante
```

On a login node, in the copied directory:

```bash
scripts/build.sh
```

The first run downloads CUTLASS (about 250 MB) and needs internet access.

The comparison with GEMMul8 and fp64-emu also needs their sources and PyTorch:

```bash
scripts/build_competitors.sh            # on a login node, about 15 minutes, 10 GB
scripts/build.sh -DOZGEMM_COMPARE=ON    # adds bench_compare
```

## Test and benchmark

The exact reference needs only Python 3.8 or newer with NumPy, and runs anywhere:

```bash
python3 -m unittest discover -s tests
```

The full test suite and the benchmarks need an A100. Submit from the project directory on Levante:

```bash
source env/local.sh
sbatch --wait slurm/test.sbatch                      # any A100
sbatch slurm/bench.sbatch ./build/<program> [args]   # 80 GB A100 only
```

Benchmark output is stored in `results/<job id>/` with the commit, tool versions
and GPU state. Jobs refuse to run if the build does not match the source.

`toolchain_check` multiplies INT8 matrices with cuBLAS and with a CUTLASS
kernel, and requires both to match a CPU result exactly.

## Layout

| Path | Content |
|---|---|
| `bench/` | Benchmark harness |
| `cmake/` | Pinned CUTLASS download |
| `env/` | Levante toolchain and personal settings template |
| `scripts/` | Copy to Levante, build, plot |
| `include/` | C++ headers: public interface, CRT constants, exact arithmetic |
| `reference/` | Exact Python reference of the scheme |
| `results/` | Raw benchmark data |
| `src/` | The library: GPU kernels and the DGEMM driver |
| `slurm/` | Test and benchmark jobs |
| `tests/` | Tests of the reference, CRT constants and harness; `tests/gpu/` compares the library with the reference |
| `tools/` | Toolchain check, CRT table generator |
| `docs/` | Plan and task list |
