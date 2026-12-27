# Tasks and success measures

Background and reasoning are in [PLAN.md](PLAN.md). Thresholds below are targets
set before measuring, using published A100 results as a guide. If one is
missed, record the measured value and the reason; do not move the target.

Notation: N = number of moduli, n = matrix size (square unless stated),
phi = exponent spread of the test matrices, k* = inner dimension below which
fusion is predicted to win.

## Day 1: exact reference and baselines

- [x] 1.1 Repo layout, CMake build, pinned CUDA and CUTLASS versions
- [x] 1.2 Slurm scripts: `gpu-devel` for tests, `gpu` for final benchmarks
- [x] 1.3 Python reference of the full scheme using big integers
- [x] 1.4 CRT table generator (Python) that writes a C++ header
- [x] 1.5 Benchmark harness: warm-up, repetitions, median, CSV output with GPU model
- [x] 1.6 Baselines: native DGEMM, `cublasGemmEx` INT8, HBM bandwidth
- [x] 1.7 Inline-PTX `mma.sync` loop for the INT8 ceiling
- [x] 1.8 Check whether cuBLAS FP64 emulation engages on A100
- [x] 1.9 Replace the assumed numbers in PLAN.md with measured ones

| Success measure | Target | Result |
|---|---|---|
| Clean build and test run on Levante | One command each | `scripts/build.sh`, `slurm/test.sbatch` |
| Reference vs exact integer product, N = 14 to 18 | 0 mismatches | 0 |
| CRT tables: moduli pairwise coprime, inverses correct | Checked by a test | Yes |
| Repeatability of baseline timings | Spread (interquartile range / median) within 3% at n >= 4096 | At most 1.6%; two GPUs within 0.6% |
| `mma.sync` loop | At least 90% of 624 TOPS | 99% (617.8 TOPS) |
| cuBLAS emulation on A100 | Clear yes or no, with evidence | Yes, it runs |

## Day 2: complete DGEMM on the cuBLAS backend

- [x] 2.1 Scaling factors per row of A and column of B (fast mode)
- [x] 2.2 FP64 to INT8 residue kernel
- [x] 2.3 INT8 GEMM per modulus through `cublasGemmEx`
- [x] 2.4 INT32 to UINT8 mod kernel (Barrett reduction)
- [x] 2.5 CRT reconstruction in exact integer arithmetic, inverse scaling, alpha/beta
- [x] 2.6 NaN/Inf detection with fallback to native DGEMM
- [x] 2.7 Test suite: residues, integer product, FP64 error, rectangular sizes, edge cases
- [x] 2.8 Per-phase timers and first breakdown plot

| Success measure | Target | Result |
|---|---|---|
| Residues and INT8 products vs reference | Bit-exact for every modulus | 0 differences, N = 2 to 20 |
| Final FP64 result vs reference, alpha = 1, beta = 0 | Bit-exact | 0 differences |
| Max relative error, N = 16, phi = 0.5 | No worse than native DGEMM | 6.6e-15, native 8.0e-13 (one sample, k = 2048) |
| Worst-case operands (all -128, largest allowed k) | No INT32 overflow | Exact |
| Phase times vs total time | Sum within 5% | **Missed for small sizes:** 1.3% or less for n >= 4096, but 6% at 2048 and 19 to 21% at 1024. Met since Day 4: with one launch for all moduli, fewer timing events are needed, and the largest difference is 3.9% |
| Throughput at n = 16384, N = 14 | At least 80% of GEMMul8's published 24.5 TFLOPS | 26.0 TFLOPS (106%) |

The missed target comes from the measurement, not from a missing cost: every
recorded event adds about 3 microseconds, and a profiled call with 16 moduli
records 36 of them. Totals are always measured without profiling.

**Minimum viable project:** everything up to here, plus the README.

## Day 3: the fused kernel

- [x] 3.1 Stock CUTLASS INT8 GEMM on SM80, compared with cuBLAS
- [x] 3.2 Custom output operator: Barrett reduction in registers, UINT8 store
- [x] 3.3 Pass the modulus as a runtime parameter, so one kernel serves all moduli
- [x] 3.4 Connect it as the `fused` backend behind the same API, and the same kernel
      without fusion as `unfused`
- [x] 3.5 Bit-exact tests of both against the `cublas` backend
- [x] 3.6 Nsight Compute profile: HBM traffic, Tensor Core use, register spills
- [x] 3.7 Measure P_fused and P_cublas, compute k*, and write the prediction down
- [x] 3.8 Decision: if k* < 1024, start Day 4 by tuning the multiply loop. Not needed:
      no crossover against `cublas`, see [PREDICTION.md](PREDICTION.md)

| Success measure | Target | Result |
|---|---|---|
| Fused output vs `cublas` backend | Bit-exact for every modulus and test size | 0 differences. All three backends also match the exact reference |
| Output traffic per element per modulus | 1 byte written, against 4 written + 4 read + 1 written | As targeted, from hardware counters (L2 cache) |
| Register spills | None | 0 bytes, fused and unfused (230 registers per thread) |
| Multiply loop efficiency | At least 90% of cuBLAS INT8 at n = 8192 | INT32 kernels of 3.1: 126% (128x128x64, 5 stages) |
| GEMM + reduction time at n = 4096 | At least 10% below the `cublas` backend | 27% below; 16% below `unfused` |

## Day 4: tuning, comparison and accuracy

- [x] Added: products of all moduli in one kernel launch, because small matrices left
      most of the GPU idle
- [x] 4.1 Python generator for kernel variants (tile shape, pipeline stages), at most 6
- [x] 4.2 Tuning script that selects the best variant per size
- [x] 4.3 Key experiment: `fused`, `unfused` and `cublas`, m = n = 8192, k = 256 to 16384
- [x] 4.4 Build GEMMul8 and fp64-emu; run them on the same GPU with the same matrices
- [x] 4.5 Run fp64-emu twice, with its fused and its cuBLAS path pinned
- [x] Added: faster scaling, residues and reconstruction, because the comparison in 4.4
      showed that these steps were the weak point at small sizes
- [x] 4.6 Square-size benchmark on the 80 GB `gpu` partition, n = 1024 to 16384
- [x] 4.7 Accuracy sweep: N = 13 to 18, phi = 0 to 4, including failing cases
- [x] 4.8 Plots: k sweep, throughput, accuracy, phase breakdown

| Success measure | Target | Result |
|---|---|---|
| All generated variants | Pass the bit-exact tests | 0 differences for all 6 variants and 20 moduli; no spills |
| k sweep | Winner clear at each k: difference larger than the timing spread, or marked as a tie | `fused` wins at every k from 256 to 16384, by 4 to 49% against `unfused`; no ties |
| End-to-end speed vs own `cublas` backend, n = 2048 to 8192 | Faster at every size tested | 18.5 / 14.0, 24.9 / 19.1 and 29.6 / 22.5 TFLOPS at 2048, 4096, 8192: 30 to 32% faster |
| End-to-end speed vs native DGEMM, n = 16384, N = 16 | At least 1.1x | 1.70x (32.1 against 18.9 TFLOPS) |
| fp64-emu at n = 8192 | Within 10% of its published 19.62 TFLOPS, or the difference explained | 21.09 TFLOPS, 7.5% above. Native DGEMM is also 5.5% above the published value |
| Accuracy limits | Smallest sufficient N stated for each phi | Error relative to abs(A) abs(B), for all k tested: 15 for phi = 0, 15 for phi = 0.5, 14 for phi = 1, 16 for phi = 1.5, 17 for phi = 2, 18 for phi = 2.5, 19 for phi = 3, 20 for phi = 3.5, none for phi = 4 |
| Reproducibility | One command regenerates all plots from the CSV files | `scripts/plot_all.py` draws all 4 figures |

## Day 5: Blackwell prediction and write-up

- [x] 5.1 Fit the performance model on part of the A100 data
- [x] 5.2 Check it on A100 sizes left out of the fit
- [x] 5.3 Compare the k* written down on Day 3 with the measured crossover
- [x] 5.4 Predict B200 and B300 separately, with an uncertainty range
- [x] 5.5 Compare with published B200 results only after the prediction is written down
- [x] 5.6 README: main plot, method, results, limits, earlier work, how to reproduce
- [x] 5.7 Review comments in every source file; clean build from a fresh clone
- [x] 5.8 Resume bullets using measured numbers only
- [x] Added: independent review of code, data and claims. Fixed the list of moduli, calls after
      an earlier error, very wide C and several statements; measured unfused panels
- [x] Added: warning about badly scaled inputs, with its hit rate and its cost measured
- [ ] 5.9 Optional: run the `cublas` backend on a rented B200

| Success measure | Target | Result |
|---|---|---|
| Fused or unfused: model picks the measured winner | At least 90% of non-tied shapes | Met: 45 of 45. Easy, because `fused` always wins. `fused` against native DGEMM: 17 of 20 |
| Model error on held-out A100 sizes | Within 10% | Missed at five values of k where the library was slow, by up to 41% of the measured time, and once by 10.4% at a small shape. All other times within 10%. With the library fixed, all 84 times of the same shapes are within 8% |
| B200 prediction vs GEMMul8's published 125 TFLOPS (n = 16384, N = 16) | Within 25% | Met: 137 predicted, 10% above. The paper now reports 137. Two errors cancel there, and small sizes are up to 5 times too fast |
| Fresh clone on Levante | Builds and passes tests using only the README | Met: builds without warnings in 3 minutes, 7 of 7 tests pass (job 30263192). Before, jobs refused to start in a plain clone |
| README | Main result and its limits visible without scrolling | Met: they end 876 pixels down in a window of 950, at the text width of GitHub. On the front page GitHub puts the list of files above |

Fixed before the check of 5.2 was run:

- "Within 10%" means every held-out time, not the average.
- Two times are tied if they are measured within 3% of each other.
- Held-out data: the products of jobs 30253162 and 30253383 (24 shapes), and a new
  benchmark of the whole DGEMM on 21 shapes that were never measured before. Its squares
  are n = 1280, 1536, 1700, 2560, 3000, 5000, 6144, 7000, 10240 and 12288, and it sweeps k
  at m = n = 2560 and 10240. Some sizes do not fit the tiles of the kernels.
- `fused` was faster than `unfused` at every shape so far, so picking that winner is easy.
  The choice between each emulation and native DGEMM is harder and is reported too, with
  the score of always giving the same answer.

## Every day

- [x] All tests pass before the day's last commit
- [x] New code is thoroughly commented, including the numerical reasoning
- [x] Raw benchmark output is saved with GPU model, CUDA version and commit hash. One early job
      (30252157) was built with uncommitted changes; no final number depends on it

## Overall success

| Level | Meaning |
|---|---|
| Minimum | Correct, tested Ozaki-II DGEMM with phase breakdown and README |
| Target | Bit-exact fused kernel, measured k sweep, and a model that predicts where fusion wins, with a checked Blackwell prediction |
| Stretch | Fused kernel matches or beats fp64-emu and GEMMul8 for n = 2048 to 8192, plus measured B200 points |

A fused kernel that is correct but not faster still counts as a result if the
profile explains why.
