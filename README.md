# When does kernel fusion pay off for FP64 emulation?

DGEMM computed on the INT8 Tensor Cores of an NVIDIA A100 with Ozaki scheme II, in CUDA C++
and CUTLASS. One kernel both multiplies and reduces its results modulo m ("fused"). It is
compared with the same kernel followed by a separate reduction ("unfused"), so the effect of
fusion is measured on its own.

![Rate of the three backends and time saved by fusion against the inner dimension](docs/figures/k_sweep.svg)

- **Fusion saves 49% of the total time at k = 256 and 4% at k = 16384** (m = n = 8192). It
  saves a fixed time per output entry, while the multiplication grows with k. The saving is
  below 3% from k = 24576 on and gone at k = 65536.
- **Up to 32.2 TFLOPS, 1.7 times native DGEMM** (n = 16384), and 25 to 38% faster than GEMMul8
  on the same GPU (without fusion: 4% slower to 32% faster). Speeds are without the input
  check, which is on by default and costs 2 to 41%.
- **Limits:** slower than native DGEMM at n = 1024, with the check also at 2048, and for k up to
  512. **Less accurate** if entries within a row of A or a column of B differ by many orders
  of magnitude. The check finds the worst such inputs, but not all; see
  [Accuracy](#accuracy). One A100 type tested; no transposed inputs.

All backends give the same result bit for bit. Small shapes are compared with an exact
reference, large ones, up to n = 8192, with each other and with native DGEMM.

## Method

An FP64 product is replaced by N products of small integers, which are exact:

1. **Scale** each row of A and column of B by a power of two and cut off the fraction.
2. **Residues:** reduce every entry modulo N coprime numbers up to 256. Each fits INT8.
3. **Multiply** the residue matrices, one INT8 product with INT32 sums for each modulus.
4. **Reduce** the sums modulo m to UINT8.
5. **Reconstruct** the exact integer result with the Chinese Remainder Theorem.
6. **Scale back** and round once to FP64.

Only steps 1 and 6 lose information. The three backends differ in steps 3 and 4:

| Backend | Step 3 | Step 4 |
|---|---|---|
| `cublas` | cuBLAS INT8 GEMM, writes INT32 | separate kernel |
| `unfused` | CUTLASS kernel, writes INT32 | the same separate kernel |
| `fused` (default) | the CUTLASS kernel of `unfused` | in registers, before UINT8 is written |

`unfused` exists only for the comparison. Measured against `cublas`, the gain of `fused` has
a second cause, a faster multiply loop. How the plan and the question developed is in
[docs/PLAN.md](docs/PLAN.md).

## Results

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

The last column compares `fused` with `unfused`. All three compute the products of all moduli
in one kernel launch. The two CUTLASS backends pick the fastest of six kernel variants for
each shape, always the same one for both.

`unfused` is the best unfused way that was found. Computing the products in panels and reducing
each at once was slower for all 15 panel sizes tried at m = n = 8192 and three values of k,
six of them small enough for the L2 cache ([details](results/README.md#would-smaller-panels-help-without-fusion)).

Without fusion, the step from INT32 to UINT8 is a separate kernel. With fusion it disappears:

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

- At n = 16384, most of the lead over GEMMul8 comes from the CUTLASS multiply loop, which is
  faster than that of cuBLAS: `unfused` is already 32% ahead, `fused` 38%. At n = 1024 it is
  fusion: `unfused` is 4% behind, `fused` 25% ahead.
- This library was improved three times after the first comparison, in which GEMMul8 was
  faster up to n = 2048. The other two were not changed. The authors of GEMMul8 suggest 14
  or 15 moduli; with 14 for both, the lead is 21 to 38%.

All three have the same error. For fp64-emu one input was transposed beforehand, as in its
published numbers.

Fewer moduli are faster and less accurate. With the fused backend, m = n = k:

| n | Native DGEMM | 14 moduli | 15 moduli | 16 moduli |
|---|---|---|---|---|
| 1024 | 15.4 | 10.9 | 10.7 | 10.2 |
| 2048 | 17.9 | 20.6 | 19.6 | 18.5 |
| 4096 | 18.6 | 28.0 | 26.4 | 24.9 |
| 8192 | 18.9 | 33.7 | 31.6 | 29.6 |
| 16384 | 18.9 | 36.5 | 34.1 | 32.1 |

Settings, more shapes and all raw data: [results/README.md](results/README.md).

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
  even 20 are. With 40 bits, 16 moduli give errors of 9.6e-08 relative to abs(A) abs(B),
  where native DGEMM has 4.7e-16.

**The library checks for this** after every call; `scaling_check()` gives the answer. From the
parts of the entries that it cuts off, it computes a bound for the average error of each row
and column of C, and warns above 1e-15. Tested with 10 new random seeds and 13 to 20 moduli:

| Input | Less accurate than native DGEMM | of these with a warning | Warnings without need |
|---|---|---|---|
| Known failure, 0 to 40 bits | 788 cases | 788 | 42 of 412 |
| Entries spread by phi = 0 to 4 | 913 cases | 681 | 114 of 1247 |
| The same, 16 moduli, k = 1024 | 41 cases | **0** | 0 of 49 |
| k = 4096 | 40 cases | 31 | 0 of 50 |
| k = 16384 | 39 cases | 39 | 6 of 51 |

- **No warning is no guarantee.** The check finds rows and columns that are bad as a whole. An
  average hides single bad entries, which is what happens for large phi, above all for small
  k. Finding them would take another matrix product.
- **The check takes time.** All other speeds on this page are measured without it;
  `options.check_scaling = false` turns it off. TFLOPS, m = n = k:

  | n | 1024 | 2048 | 4096 | 8192 | 16384 |
  |---|---|---|---|---|---|
  | Native DGEMM | 15.3 | 17.8 | 18.7 | 18.8 | 19.0 |
  | `fused` | 10.5 | 18.9 | 24.9 | 29.8 | 32.2 |
  | `fused` with the check (default) | 7.5 | 16.1 | 23.2 | 28.6 | 31.7 |

Details: [results/README.md](results/README.md).

## Performance model

`scripts/perf_model.py` describes the time of each step by a fixed cost and a cost per unit of
work, fitted to part of the A100 data.

- **On shapes it had not seen,** the first check missed the target of 10%: at five of 21 shapes
  all emulated times were 23 to 71% longer than predicted. This exposed a slowdown in the
  library for k that are not close to a multiple of 32. With that fixed, all 84 times are
  within 8%, with the same parameters.
- **Winner:** before the fix, the model picked the faster of `fused` and native DGEMM at 17 of
  20 shapes. Always giving the same answer would be right at 11.
- **Range:** fitted for k up to 16384. At k = 65536 it is 10 to 19% too fast.
- **Blackwell:** scaled with published hardware figures, it predicts 137 TFLOPS for GEMMul8 on
  a B200 (n = 16384), where 125 and later 137 were published. Two errors cancel in this
  number, and at n = 1024 the prediction is 4 to 5 times too fast. No Blackwell GPU was used
  here.

Reports: [on the A100](results/README.md#does-the-model-predict-other-shapes),
[the predicted crossover](docs/PREDICTION.md), [Blackwell](docs/PREDICTION_BLACKWELL.md).

## Earlier work

The algorithm and the idea of fusing the reduction are not new:

- Ozaki scheme II: [Ozaki, Uchino, Imamura](https://arxiv.org/abs/2504.08009). It extends the
  scheme of Ozaki et al. (2012).
- [GEMMul8](https://github.com/RIKEN-RCCS/GEMMul8) ([paper](https://arxiv.org/abs/2508.03984)):
  Ozaki-II on cuBLAS products, not fused.
- [fp64-emu](https://github.com/CharlesCNorton/fp64-emu): a fused kernel for Ampere, written
  before this one.
- [EmuGEMM](https://arxiv.org/abs/2606.25453): fused kernels for Hopper and Blackwell.
- cuBLAS has its own FP64 emulation, with Ozaki-II since CUDA 13.4.2.

What this project adds is the controlled comparison with and without fusion on the A100, and a
model that was checked against it. The kernels are written independently on top of
[CUTLASS](https://github.com/NVIDIA/cutlass).

## Use

```cpp
#include "ozgemm/dgemm.h"

ozgemm::Dgemm gemm;        // keeps its workspace between calls
ozgemm::Options options;   // 16 moduli and the fused kernel by default
// C = alpha * A * B + beta * C, column-major matrices in GPU memory
ozgemm::Status status = gemm.run(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, options);

ozgemm::ScalingCheck check;
status = gemm.scaling_check(&check);   // waits for the GPU
if (check.warning) { /* badly scaled: use more moduli or native DGEMM */ }
```

- No transposed inputs, one GPU, k at most 131071.
- Inputs with NaN or Inf are passed on to native DGEMM. Small matrices are not, although
  native DGEMM is faster for them.
- At n = 16384 the workspace takes about 13 GB with `fused` and 30 GB with the other two
  backends. For these, `options.single_launch = false` reduces it to 14 GB, but is slower for
  small matrices.

## Reproduce

Needs an A100. The scripts are written for the cluster Levante of DKRZ, whose modules and
paths are in `env/levante.sh`. Elsewhere, change that file and the headers in `slurm/`.

| Component | Pinned version | Where it is set |
|---|---|---|
| CUDA (nvcc, cuBLAS) | 13.3.0 | `env/levante.sh`, checked in `CMakeLists.txt` |
| CUTLASS | 4.9.0, commit `0383f97e` | `cmake/Cutlass.cmake` |
| GCC | 13.4.0 | `env/levante.sh` |
| CMake | 3.31.12 | `env/levante.sh` |

Tested with driver 580.196.11 on A100-SXM4 GPUs with 40 and 80 GB.

**Build,** in a clone of this repository on a login node:

```bash
cp env/local.sh.example env/local.sh   # then set your Slurm account
scripts/build.sh
```

The first run downloads CUTLASS (about 250 MB) and needs internet access. To edit on another
computer instead, set the path in `env/local.sh` there and copy the source tree with
`scripts/sync.sh`.

**Test,** from the same directory:

```bash
source env/local.sh
sbatch --wait slurm/test.sbatch        # any A100, about one minute
```

The exit code is 0 if all tests pass; the output is in `slurm-oz-test-<job id>.out`. The tests
that need no GPU run anywhere with Python 3.8 or newer and NumPy:

```bash
python3 -m unittest discover -s tests
```

**Benchmark,** on an 80 GB A100:

```bash
sbatch slurm/bench.sbatch ./build/bench_dgemm --moduli 16 \
    --k-values 256,512,1024,2048,4096,16384     # the first table and figure above
```

Each program in `bench/` explains its options at the top. The output is stored in
`results/<job id>/` with the commit, tool versions and GPU state. Jobs refuse to run if the
build does not match the source.

The comparison with GEMMul8 and fp64-emu also needs their sources and PyTorch:

```bash
scripts/build_competitors.sh            # on a login node, about 15 minutes, 10 GB
scripts/build.sh -DOZGEMM_COMPARE=ON    # adds bench_compare
```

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
| `src/`, `include/` | The library: GPU kernels, the DGEMM driver, exact arithmetic |
| `reference/` | Exact Python reference of the scheme |
| `tests/` | Tests of everything; `tests/gpu/` compares the library with the reference |
| `bench/` | Benchmarks and their harness |
| `results/` | Raw benchmark data and what follows from it |
| `scripts/` | Build, copy, plot, performance model |
| `tools/` | Generators for CRT tables and kernel variants, tuning, fitted model |
| `docs/` | Plan, predictions, task list with success measures |
| `slurm/`, `env/`, `cmake/` | Jobs, toolchain, pinned CUTLASS |
