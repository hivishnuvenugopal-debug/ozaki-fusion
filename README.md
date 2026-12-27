# FP64 matrix multiplication on INT8 Tensor Cores

A study of when kernel fusion pays off for Ozaki-II DGEMM emulation on NVIDIA
A100. **Work in progress:** the emulated DGEMM works with three backends for the
INT8 products: cuBLAS, a CUTLASS kernel, and the same CUTLASS kernel with the modular
reduction fused into it. All three match an exact reference bit for bit. Fusion
saves 4 to 23% of the total time for square matrices, and up to 49%
for short inner dimensions.

See [docs/PLAN.md](docs/PLAN.md) for the question, method and earlier work, and
[docs/TASKS.md](docs/TASKS.md) for progress.

## Results so far

![Rate of the three backends and time saved by fusion against the inner dimension](docs/figures/k_sweep.svg)

Throughput in TFLOPS of the three backends with 16 moduli on an A100-SXM4-80GB,
uniform random matrices:

| m = n | k | Native DGEMM | `cublas` | `unfused` | `fused` | Time saved by fusion alone |
|---|---|---|---|---|---|---|
| 1024 | 1024 | 15.4 | 7.5 | 7.8 | 10.2 | 23% |
| 2048 | 2048 | 17.9 | 14.0 | 15.0 | 18.5 | 19% |
| 4096 | 4096 | 18.6 | 19.1 | 21.5 | 24.9 | 13% |
| 8192 | 8192 | 18.9 | 22.5 | 26.8 | 29.6 | 9% |
| 16384 | 16384 | 18.9 | 23.9 | 30.7 | 32.1 | 4% |
| 8192 | 256 | 16.8 | 4.2 | 4.4 | 8.6 | 49% |
| 8192 | 1024 | 18.7 | 11.9 | 12.7 | 19.3 | 34% |
| 8192 | 4096 | 18.7 | 20.3 | 23.0 | 27.0 | 15% |

The last column compares `fused` with `unfused`, which differ in nothing else. The
rest of the gain over `cublas` comes from a faster multiply loop. All three compute the
products of all moduli in one kernel launch. The two CUTLASS backends pick the fastest
of six kernel variants for each shape, always the same one for both. How well the
saving was predicted beforehand is in [docs/PREDICTION.md](docs/PREDICTION.md).

Without fusion, the step from INT32 to UINT8 is a separate kernel. With fusion it
disappears:

![Time of each step relative to native DGEMM, without and with fusion](docs/figures/phases.svg)

Compared with two other Ozaki-II libraries on the same GPU and the same matrices,
16 moduli, m = n = k. Bold: fastest emulation.

![Throughput of three Ozaki-II libraries against the matrix size](docs/figures/throughput.svg)

| n | Native DGEMM | This library, `fused` | GEMMul8 | fp64-emu |
|---|---|---|---|---|
| 1024 | 15.6 | **10.2** | 8.2 | 4.8 |
| 2048 | 17.7 | **18.8** | 14.4 | 10.6 |
| 4096 | 18.4 | **25.1** | 19.7 | 16.8 |
| 8192 | 18.9 | **29.5** | 22.5 | 21.1 |
| 16384 | 19.0 | **32.2** | 23.3 | 23.0 |

All three have the same error. For fp64-emu one input was transposed beforehand, as
in its published numbers. Settings and details:
[results/README.md](results/README.md).

Fewer moduli are faster and less accurate. With the fused backend, m = n = k:

| n | Native DGEMM | 14 moduli | 15 moduli | 16 moduli |
|---|---|---|---|---|
| 1024 | 15.4 | 10.9 | 10.7 | 10.2 |
| 2048 | 17.9 | 20.6 | 19.6 | 18.5 |
| 4096 | 18.6 | 28.0 | 26.4 | 24.9 |
| 8192 | 18.9 | 33.7 | 31.6 | 29.6 |
| 16384 | 18.9 | 36.5 | 34.1 | 32.1 |

For these shapes, the `fused` backend is faster than native DGEMM from n = 2048 on, but
not at n = 1024.

## Accuracy

The emulation is not a drop-in replacement for every input. It scales whole rows of A
and columns of B, so it loses small entries that stand next to large ones. Smallest
number of moduli whose largest error is no larger than that of native DGEMM, for entries
(uniform - 0.5) exp(phi normal) and k = 1024, 4096 and 16384:

| Spread phi | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| Error relative to abs(A) abs(B) | 15 | 15 | 14 | 16 | 17 | 18 | 19 | 20 | none |
| Error relative to the exact entry | 15 | 16 | 15 | 15 | 16 | 17 | 16 | 18 | 20 |

![Largest error against the spread of the exponents for 14 to 20 moduli](docs/figures/accuracy.svg)

- "none": not even the maximum of 20 moduli is enough.
- The default of 16 moduli is enough up to phi = 1.5.
- **Known failure:** the columns of A have very different sizes and the rows of B make
  up for it. 16 moduli are enough for sizes spread over 10 bits, but from 30 bits on not
  even 20 are. With 40 bits, 16 moduli give errors of 1.1e-07 relative to abs(A) abs(B),
  where native DGEMM has 4.7e-16. The library does not detect such inputs.

Details: [results/README.md](results/README.md).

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

To tune the kernels again, for example for another GPU:

```bash
sbatch slurm/bench.sbatch ./build/bench_variants     # times all variants
python3 tools/tune_kernels.py results/<job id>/variants.csv
```

This updates `tools/tuned_kernels.csv`, from which the build generates the selection.
The list of variants is in `tools/gen_kernel_variants.py`.

To draw all figures from the stored results (needs matplotlib 3.6 or newer):

```bash
python3 scripts/plot_all.py
```

`toolchain_check` multiplies INT8 matrices with cuBLAS and with a CUTLASS
kernel, and requires both to match a CPU result exactly.

To fit the performance model to stored results (needs NumPy):

```bash
python3 scripts/perf_model.py fit tools/a100_model.json \
    --products results/30253160/variants.csv results/30253161/variants.csv \
    --steps results/30253384
```

The model is explained at the top of `scripts/perf_model.py`. To predict Blackwell GPUs
from it, see [docs/PREDICTION_BLACKWELL.md](docs/PREDICTION_BLACKWELL.md):

```bash
python3 scripts/predict_blackwell.py tools/a100_model.json
```

## Layout

| Path | Content |
|---|---|
| `bench/` | Benchmark harness |
| `cmake/` | Pinned CUTLASS download |
| `env/` | Levante toolchain and personal settings template |
| `scripts/` | Copy to Levante, build, plot, performance model |
| `include/` | C++ headers: public interface, CRT constants, exact arithmetic |
| `reference/` | Exact Python reference of the scheme |
| `results/` | Raw benchmark data |
| `src/` | The library: GPU kernels and the DGEMM driver |
| `slurm/` | Test and benchmark jobs |
| `tests/` | Tests of the reference, CRT constants and harness; `tests/gpu/` compares the library with the reference |
| `tools/` | Toolchain check, generators for CRT tables and kernel variants, tuning script and its result, fitted model |
| `docs/` | Plan and task list |
