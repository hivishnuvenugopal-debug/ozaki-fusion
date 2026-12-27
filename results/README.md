# Raw benchmark results

One directory per Slurm job. `provenance.txt` holds the commit, tool versions
and GPU state; each CSV row also names the GPU and commit. Files are never edited.

| Job | Content |
|---|---|
| 30233409, 30233410 | A100 80 GB baselines (`bench_baselines`): native DGEMM, cuBLAS INT8, memory bandwidth. Same program on two different GPUs |
| 30233509 | INT8 Tensor Core ceiling (`bench_mma_peak`): `w` = warps per block, `c` = independent sums per warp |
| 30233550 | FP64 emulation built into cuBLAS (`bench_cublas_emulation`) against native DGEMM, for several bit counts |
| 30242347 | Emulated against native DGEMM (`bench_dgemm`), n = 1024 to 16384, with the time of each phase in `phases.csv` |
| 30250563 | CUTLASS INT8 kernels against cuBLAS (`bench_int8_gemm`), both with INT32 output. Names: tile M x N x K, `p` = pipeline stages, `s` = block swizzle |
| 30250954 | Hardware counters of the kernels (`scripts/profile.sh`, `bench_fusion --once yes`), m = n = 8192, k = 1024 and 8192. The profiler's status lines were removed because they contained a personal path |
| 30250955 | `bench_fusion` at k = 1024 and 4096: calibration of the prediction |
| 30250984 | `bench_fusion`, sweep over k and square sizes, measured after the prediction |
| 30251041 | `bench_dgemm` with all three backends, 16 moduli |
| 30252157 | This library, GEMMul8 and fp64-emu on the same matrices (`bench_compare`), with the error of each result in `accuracy.csv`. Built with uncommitted changes, so it is only used to show the state before the improvements. The other libraries and native DGEMM are within 2.2% of the final job 30253709 |
| 30252009 | The benchmark that comes with fp64-emu, unchanged (`scripts/run_fp64_emu_benchmark.sh`) |
| 30252010 | `bench_int8_gemm` again, with cuBLAS also given 32 and 256 MiB of workspace |
| 30252456 | `bench_dgemm` with all three backends and 14 to 16 moduli, after scaling, residues and reconstruction were made faster |
| 30252457 | `bench_compare` again with the faster steps |
| 30252799 | `bench_dgemm` with all three backends and 14 to 16 moduli, with the products of all moduli in one kernel launch |
| 30252800 | One launch for all moduli against one launch each (variants ending in `-each`), 16 moduli, same GPU and run |
| 30252801 | `bench_compare` again with one launch for all moduli |
| 30253160, 30253161 | Six kernel variants on 27 shapes (`bench_variants`), input of the tuning |
| 30253162 | The same on 12 other shapes. It exposed a weakness of the first selection rule |
| 30253383 | The same on 12 further shapes, to judge the final selection |
| 30253384 | `bench_dgemm`, 16 moduli, with a sweep over k. `@128x128x64-p5-s8` means that this variant was used for all shapes, as before the tuning |
| 30253385 | `bench_dgemm`, 14 and 15 moduli |
| 30262589, 30262590 | `bench_dgemm`, 16 moduli, 21 shapes that were not measured before, to check the performance model |
| 30262636 | `bench_dgemm` at m = n = 2560 with neighbouring values of k, to find out why some of them are slow |
| 30262697, 30262698 | The 21 shapes of 30262589 and 30262590 again, after k is rounded up to a multiple of 64 |
| 30262891 | `bench_dgemm` at m = n = 8192 with k up to 65536, to look for the crossover predicted on Day 3 |
| 30253708 | Accuracy for 13 to 20 moduli and widely spread exponents (`bench_accuracy`), 10 random seeds, with the old list of moduli (see below) |
| 30253709 | `bench_compare` again with the tuned kernels |
| 30263548 | Accuracy again with the final list of moduli |
| 30263550 | `bench_dgemm`, 16 moduli, with the final list of moduli |
| 30263937 | Accuracy with 10 other random seeds and the answer of the check for badly scaled inputs |
| 30264222 | `bench_dgemm`, `fused` without and with (`-checked`) this check |
| 30263547, 30263551, 30263549 | Unfused products in panels (`bench_panels`), k = 256, 1024, 4096 |

**The list of moduli changed at the end.** Jobs before 30263547 used one without 241, although
it is coprime to all others. The final list has 241 and drops 167, which gives 0.3 bits more
for 16 moduli. The amount of work is the same: all times of job 30263550 are within 1% of
those of 30253384, so the earlier timings are still valid. The accuracy was measured again.

## How does this library compare with GEMMul8 and fp64-emu?

It is the fastest of the three at every size and inner dimension tried. Native DGEMM is
still faster than all of them at n = 1024 and at k = 256. Rates in TFLOPS, job 30253709,
m = n; 16 moduli unless stated otherwise:

| Variant | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | k = 1024 | k = 4096 |
|---|---|---|---|---|---|---|---|---|
| Native DGEMM | 15.6 | 17.7 | 18.4 | 18.9 | 19.0 | 16.7 | 18.5 | 18.9 |
| This library, `fused` | 10.2 | 18.8 | 25.1 | 29.5 | 32.2 | 8.6 | 19.5 | 27.2 |
| GEMMul8, fast mode | 8.2 | 14.4 | 19.7 | 22.5 | 23.3 | 4.9 | 13.0 | 20.8 |
| fp64-emu, A transposed beforehand | 4.8 | 10.6 | 16.8 | 21.1 | 23.0 | 3.5 | 10.2 | 18.5 |
| fp64-emu, standard layout | 4.5 | 8.5 | 13.2 | 16.8 | 19.1 | 3.0 | 8.2 | 14.4 |
| This library, `fused`, 14 moduli | 11.0 | 20.6 | 28.2 | 33.5 | 36.6 | 9.4 | 21.6 | 30.7 |
| GEMMul8, fast mode, 14 moduli | 9.1 | 16.2 | 22.2 | 25.7 | 26.6 | 5.4 | 14.6 | 23.6 |

- All variants use the same input memory, cuBLAS 13.3 and timing code. fp64-emu
  chooses its path itself, except for the standard layout at n = 16384 (see below).
- GEMMul8 runs in the mode its authors recommend for most cases, with the cuBLAS
  workspace they recommend. They suggest 14 or 15 moduli.
- **This library was improved three times after the first comparison**; the other two were
  not changed. Rates of `fused` for the square sizes:

  | Job | n = 1024 | 2048 | 4096 | 8192 | 16384 |
  |---|---|---|---|---|---|
  | 30252157, first comparison | 4.3 | 11.1 | 20.2 | 26.1 | 29.2 |
  | 30252457, faster steps around the products | 6.5 | 15.2 | 23.7 | 28.8 | 31.2 |
  | 30252801, one launch for all moduli | 10.2 | 18.9 | 25.2 | 29.4 | 31.4 |
  | 30253709, kernel variant chosen for the shape | 10.2 | 18.8 | 25.1 | 29.5 | 32.2 |

  GEMMul8 was faster at n = 1024 in the first two, and at n = 2048 in the first. The
  changes are described below.
- **Fusion is only part of the lead.** Rate relative to GEMMul8, 16 moduli each:

  | Backend | n = 1024 | 2048 | 4096 | 8192 | 16384 |
  |---|---|---|---|---|---|
  | `fused` | +25% | +30% | +27% | +31% | +38% |
  | `unfused` | -4% | +4% | +10% | +19% | +32% |
  | `cublas` | -9% | -3% | -3% | +1% | +2% |

  For large matrices, most of it is the CUTLASS multiply loop.
- **Accuracy.** With 16 moduli, all three libraries have the same error in every
  shape, and so do this library and GEMMul8 with 14 or 15. fp64-emu with 15 has a
  larger error at n = 16384 (1.1e-17 against 3.0e-18). Largest error of 256 sampled entries, relative to |A| |B|, over all
  shapes: native 2.6e-16, 14 moduli 3.1e-16, 15 and 16 moduli 1.5e-17. These
  entries, uniform - 0.5, are the easiest case; see the next section.

**fp64-emu with each path pinned**, in TFLOPS, 16 moduli (job 30253709):

| Path | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | k = 1024 | k = 4096 |
|---|---|---|---|---|---|---|---|---|
| Fused, A transposed beforehand | 4.8 | 8.7 | 13.4 | 17.0 | 19.2 | 3.0 | 8.2 | 14.5 |
| cuBLAS, A transposed beforehand | 4.4 | 10.6 | 16.8 | 21.3 | 23.0 | 3.5 | 10.2 | 18.6 |
| Fused, standard layout | 4.5 | 8.5 | 13.2 | 16.6 | 19.1 | 3.0 | 8.2 | 14.4 |
| cuBLAS, standard layout | 2.1 | 3.4 | 3.9 | 4.1 | fails | 2.2 | 3.5 | 4.0 |

- With A transposed beforehand, its fused kernel wins only at n = 1024 on this GPU.
  In this library the fused kernel wins at every shape. Fusion only pays off if the
  multiply loop is fast enough. The two fused kernels also differ in other ways, so
  this is not a controlled comparison; `unfused` against `fused` is.
- The last path stops with an illegal memory access at n = k = 12288, 14336 and
  16384, also when called from the library's own Python interface. The automatic
  mode tries it too, so both are left out at n = 16384. The cause was not looked for.

**Check against published numbers**, n = 8192 (job 30252009):

| fp64-emu benchmark | Published | Here | Difference |
|---|---|---|---|
| Native DGEMM | 18.05 | 19.05 | +5.5% |
| Default, 16 moduli | 19.62 | 21.09 | +7.5% |
| 15 moduli | 20.97 | 22.36 | +6.6% |

GEMMul8 publishes 24.5 TFLOPS at n = 16384 with 14 moduli; here it reaches 26.3.
Neither library runs below its published speed, so the comparison does not put them
at a disadvantage.

## When is the emulation as accurate as native DGEMM?

It depends on how widely the exponents of the entries are spread, and on what the error
is compared with. Job 30263548: m = n = 1024, all entries checked against a reference in
twice the working precision, 10 random seeds. A number of moduli is sufficient if its
largest error is not larger than the largest error of native DGEMM.

Entries (uniform - 0.5) exp(phi normal), as in the papers. Smallest sufficient number of
moduli for k = 1024 / 4096 / 16384:

| Error relative to | phi = 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 |
|---|---|---|---|---|---|---|---|---|---|
| exact entry | 15 / 15 / 14 | 15 / 16 / 15 | 15 / 15 / 14 | 15 / 15 / 15 | 15 / 16 / 16 | 16 / 17 / 16 | 16 / 16 / 16 | 18 / 17 / 17 | 20 / 18 / 17 |
| abs(A) abs(B) | 14 / 14 / 15 | 14 / 14 / 15 | 14 / 14 / 14 | 16 / 15 / 15 | 17 / 16 / 16 | 18 / 17 / 17 | 19 / 18 / 18 | 20 / 20 / 19 | none / none / 20 |
| norm of the row of A times norm of the column of B | 14 / 14 / 15 | 14 / 14 / 15 | 14 / 14 / 14 | 14 / 14 / 13 | 13 / 13 / 13 | 13 / 13 / 13 | 13 / 13 / 13 | 13 / 13 / 13 | 13 / 13 / 13 |

- **Measured by norms, 15 moduli are enough** for all these inputs. This is what the scheme
  promises: it scales each row of A and column of B by its norm.
- **Measured by abs(A) abs(B), the limit moves up by about one modulus for every 0.5 of
  phi.** Native DGEMM keeps every product to 53 bits, however small. The emulation cuts
  off the same absolute amount everywhere, which hurts entries of C that are sums of
  small products only.
- The error relative to the exact entry depends on the few entries where the sum happens
  to cancel, so its limits vary by one modulus from case to case.
- "none" means that the maximum of 20 moduli was not enough.
- phi = 0 looks better than it should. All its entries are multiples of 2^-53, so from 15
  moduli on nothing is cut off at all. This holds for the speed comparison above too.
  Entries of real data are not on such a grid; phi = 0.5 is closer to them.

Largest error relative to abs(A) abs(B), k = 16384:

| phi | Native | 14 moduli | 15 | 16 | 17 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| 0 | 3.2e-16 | 3.4e-16 | 3.5e-18 | 3.5e-18 | 3.5e-18 | 3.5e-18 | 3.5e-18 |
| 0.5 | 4.7e-16 | 6.5e-16 | 3.5e-17 | 5.7e-18 | 5.5e-18 | 5.5e-18 | 5.5e-18 |
| 1 | 3.0e-15 | 1.2e-15 | 6.9e-17 | 2.2e-17 | 2.2e-17 | 2.2e-17 | 2.2e-17 |
| 2 | 1.5e-14 | 5.1e-13 | 4.1e-14 | 2.4e-15 | 2.4e-16 | 1.1e-16 | 1.1e-16 |
| 3 | 1.9e-14 | 3.8e-10 | 2.8e-11 | 1.7e-12 | 1.2e-13 | 5.8e-15 | 1.1e-16 |
| 4 | 2.1e-14 | 2.2e-07 | 9.0e-09 | 4.0e-10 | 4.5e-11 | 3.5e-12 | 2.0e-14 |

**An input for which the emulation fails.** Entries as for phi = 0.5, but column l of A
is multiplied by 2^g and row l of B by 2^-g, with random g spread over the given number
of bits. The exact product and native DGEMM do not change at all. Largest error relative
to abs(A) abs(B), k = 16384:

| Spread in bits | Native | 14 moduli | 15 | 16 | 17 | 18 | 20 |
|---|---|---|---|---|---|---|---|
| 0 | 4.7e-16 | 6.5e-16 | 3.5e-17 | 5.7e-18 | 5.5e-18 | 5.5e-18 | 5.5e-18 |
| 10 | 4.7e-16 | 5.0e-14 | 3.2e-15 | 1.9e-16 | 2.4e-17 | 5.7e-18 | 5.5e-18 |
| 20 | 4.7e-16 | 3.7e-11 | 2.3e-12 | 1.5e-13 | 9.4e-15 | 6.6e-16 | 7.4e-18 |
| 30 | 4.7e-16 | 1.5e-08 | 1.8e-09 | 1.2e-10 | 7.6e-12 | 5.2e-13 | 3.8e-15 |
| 40 | 4.7e-16 | 1.4e-05 | 1.0e-06 | 9.6e-08 | 6.7e-09 | 4.2e-10 | 2.9e-12 |

Each modulus adds about 4 bits, and each bit of spread costs almost one. 16 moduli are
enough for 10 bits, 19 for 20 bits, and for 30 bits or more no available number is.
Relative to the exact entry it is one modulus more. With 40 bits and 16 moduli, the error
of the worst entry is 24 times the entry itself. Such inputs would have to be rescaled
before the call. The library warns about them, see the next section.

All numbers: `python3 scripts/summarize_accuracy.py results/30263548/accuracy_sweep.csv`.

## Does the library notice badly scaled inputs?

It notices the failure above every time, but not every inaccurate result. The check bounds the
average error of each row and column of C relative to abs(A) abs(B), and warns if the largest is
above 1e-15. The limit was chosen in a small experiment with the Python reference, which is not
stored here, on inputs of the same two kinds. Job 30263937 uses new random seeds, but it does
not show how the check does on other kinds of input. "Inaccurate" means that the largest error relative to abs(A)
abs(B) is above that of native DGEMM:

| Input | Moduli | Inaccurate, warning | Inaccurate, no warning | Accurate, warning | Accurate, no warning |
|---|---|---|---|---|---|
| Graded, 0 to 40 bits | 13 to 20 | 788 | 0 | 42 | 370 |
| | 16 | 90 | 0 | 20 | 40 |
| phi = 0 to 4 | 13 to 20 | 681 | 232 | 114 | 1133 |
| | 16 | 70 | 50 | 6 | 144 |
| | 16, k = 1024 | 0 | 41 | 0 | 49 |
| | 16, k = 4096 | 31 | 9 | 0 | 50 |
| | 16, k = 16384 | 39 | 0 | 6 | 45 |

The cases are not independent: the same matrices are used for all numbers of moduli.

- **For graded inputs, whole rows and columns are bad**, so the average shows it.
- **For large phi, only a few entries are bad.** The average stays small and the check is often
  silent. With 16 moduli it missed every inaccurate case at k = 1024 and none at k = 16384: a
  small k leaves more bits for each entry, so the average falls while the worst entry stays.
  With 16 moduli, the largest error without a warning is 2.2e-09, at phi = 4. A bound for
  each entry would need abs(A) abs(B), which is as much work as another DGEMM.
- Warnings without need come from cases close to the limit. With 16 moduli and graded inputs,
  all 20 are at 10 bits, the largest spread for which 16 moduli are enough.
- Nothing is cut off from integers of moderate size, so they never cause a warning.

Time of `fused` with the check, job 30264222:

| | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | k = 1024 | k = 4096 |
|---|---|---|---|---|---|---|---|---|
| Without, ms | 0.204 | 0.908 | 5.48 | 36.7 | 272.9 | 4.00 | 7.07 | 20.2 |
| With, ms | 0.292 | 1.073 | 5.90 | 38.3 | 278.4 | 4.20 | 7.36 | 21.0 |
| Extra | 43% | 18% | 8% | 5% | 2% | 5% | 4% | 4% |

It reads both matrices twice more, and starts eight small kernels, which is what costs most for
small matrices. At n = 2048, `fused` is faster than native DGEMM only without the check. All
other results in this file were measured without it.

## How much faster are the steps around the products?

GPU time in ms with 16 moduli and the fused backend, before (job 30251041) and after
(job 30252456). The results are the same bit for bit.

| Step | n = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 |
|---|---|---|---|---|---|---|
| Scaling | 0.132 to 0.038 | 0.245 to 0.072 | 0.43 to 0.18 | 1.36 to 0.63 | 4.9 to 2.4 | 0.24 to 0.06 |
| Residues | 0.072 to 0.049 | 0.222 to 0.158 | 0.81 to 0.64 | 3.34 to 2.43 | 15.0 to 9.8 | 0.13 to 0.08 |
| Reconstruction | 0.089 to 0.034 | 0.289 to 0.110 | 0.97 to 0.42 | 3.94 to 1.63 | 16.0 to 6.4 | 3.77 to 1.54 |
| Whole call, without profiling | 0.502 to 0.328 | 1.54 to 1.13 | 6.71 to 5.80 | 41.7 to 38.2 | 296 to 283 | 6.61 to 4.15 |

- **Scaling:** one pass over each input instead of two, and more, smaller blocks for
  small matrices. The GPU no longer waits for the CPU to check for NaN and Inf.
- **Residues:** each entry is cut into 22-bit integers, so that 32-bit arithmetic
  replaces FP64 rounding, which the GPU does at a low rate. The kernel for A now
  reads and writes whole cache lines. Before that change it took 1.84 ms at n = 8192
  against 1.13 ms for B, with exactly the same number of instructions.
- **Reconstruction:** groups of up to four moduli are combined in 32 bits first. With
  16 moduli the weighted sum takes 28 wide multiplications per entry instead of 80,
  plus two per group for the reduction, and 128-bit numbers instead of 160-bit ones.
  One load fetches the residues of four entries.

These steps are the same for all backends. With less time spent there, the share that
fusion saves is larger than in job 30251041.

## Is one launch for all moduli faster than one launch each?

Yes for small matrices. Whole call in ms, 16 moduli, job 30252800, one launch each and
one launch for all:

| Backend | n = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 |
|---|---|---|---|---|---|---|
| `cublas` | 0.404 to 0.292 | 1.40 to 1.23 | 7.47 to 7.19 | 49.1 to 49.1 | 371 to 370 | 8.55 to 8.23 |
| `unfused` | 0.393 to 0.275 | 1.30 to 1.14 | 6.73 to 6.38 | 41.6 to 41.4 | 295 to 297 | 8.12 to 7.79 |
| `fused` | 0.328 to 0.211 | 1.13 to 0.920 | 5.80 to 5.52 | 38.2 to 37.9 | 282 to 282 | 4.16 to 4.06 |
| Fusion saves, one launch each | 17% | 13% | 14% | 8% | 4% | 49% |
| Fusion saves, one launch for all | 23% | 19% | 13% | 8% | 5% | 48% |

- At n = 1024 a product consists of 64 blocks, fewer than the 108 processors of the GPU.
  With a launch per modulus the next product only starts when the last block of the
  previous one is done. In one launch, blocks of the next modulus fill the gap.
- With m = n = 8192 or larger a product has at least 4096 blocks and the gaps hardly
  matter: less than 1% for k = n, and 2 to 4% for k = 256, where each block is short.
- The results are the same bit for bit, and the kernels still spill no registers.
- **Memory:** without fusion, the INT32 products of all moduli now have to exist at
  the same time: 17 GB at n = 16384 instead of 1 GB. The fused kernel needs none.
- cuBLAS gets the same treatment through `cublasGemmStridedBatchedEx`, so that all
  three backends stay comparable.

## When does fusion pay off?

At every k from 256 to 16384, and most for small k. Rates in TFLOPS of the whole DGEMM,
m = n = 8192, 16 moduli, job 30253384:

| k | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|---|---|
| Native DGEMM | 16.8 | 18.3 | 18.7 | 18.7 | 18.7 | 18.9 | 18.9 |
| `cublas` | 4.2 | 7.4 | 11.9 | 16.6 | 20.3 | 22.5 | 23.1 |
| `unfused` | 4.4 | 7.8 | 12.7 | 18.2 | 23.0 | 26.8 | 29.3 |
| `fused` | 8.6 | 13.8 | 19.3 | 23.7 | 27.0 | 29.6 | 30.6 |
| Fusion alone saves | 49% | 43% | 34% | 23% | 15% | 9% | 4% |
| `fused` saves against `cublas` | 51% | 46% | 38% | 30% | 25% | 24% | 25% |

- There is no crossover: `fused` is the fastest emulation at each k. The middle halves
  of the measured times of `fused` and `unfused` do not overlap anywhere.
- Fusion saves memory traffic for each output entry, whatever k is, while the time of
  the products grows with k. So the share that it saves falls as k grows.
- `fused` overtakes native DGEMM between k = 512 and 1024.

## Would smaller panels help without fusion?

No. `unfused` computes the products of all moduli, 4 GB of INT32 at m = n = 8192, and then
reduces them, so they go through GPU memory. `bench_panels` computes some columns for some
moduli at a time and reduces them at once, while they may still be in the L2 cache of 40 MB.
Time from INT8 to UINT8 residues relative to `unfused`, m = n = 8192, 16 moduli:

| INT32 per panel | k = 256 | k = 1024 | k = 4096 |
|---|---|---|---|
| 16 MB (512 columns, 1 modulus) | +16% | +28% | +28% |
| 32 MB (1024 columns, 1 modulus) | +21% | +19% | +11% |
| 256 MB (2048 columns, 4 moduli) | +2.2% | +2.3% | +1.7% |
| Best of 15 panel shapes | +2.0% | +2.3% | +1.7% |
| `fused`, for comparison | -62% | -42% | -17% |

All panel shapes are slower. The six that fit the cache are slower by 11 to 79%. The likely
reason is that panels need more launches, each of which waits for the previous one. Cache use
was not measured. Not tried: several launches at the same time in different streams.

## What does the time consist of?

`scripts/perf_model.py` describes the time of each step by a fixed cost and a cost for
each unit of work. It was fitted to jobs 30253160, 30253161 and 30253384, all with 16
moduli. Jobs 30253162 and 30253383 are kept for checking it. They were
used before to judge the kernel selection, but not in the fit.

| Part | Fitted value |
|---|---|
| Multiply loop, CUTLASS kernels | 557 TOPS, 89% of the INT8 peak |
| Multiply loop, cuBLAS | 589 TOPS at k = 256, falling to 394 at k = 16384 |
| Output entry in the fused kernel, for each modulus | 1.30 ps |
| Writing INT32 instead, in the unfused kernel | 0.27 ps more |
| Separate reduction | 3.02 ps |
| Scaling / residues / reconstruction, memory traffic | 1.81 / 1.33 / 1.03 TB/s |

- **What fusion saves is 3.3 ps for each output entry and modulus**, 92% of it the
  separate reduction. The model takes this as independent of k, and that fits the data.
- The time of a whole DGEMM is the sum of its steps: the predicted sum differs from the
  time measured without events between the steps by 1.2% on average and 6.8% at most (33
  cases). Those times come from the same job as the steps, so this does not yet test
  other shapes.
- Mean errors on the fitted data are 0.5 to 4.3% for the steps. The largest are in short
  steps: 18% for the reduction at n = 1024 and 15% for the scaling at k = 256.
- For small outputs, the model rounds the number of blocks up to a multiple of 108, the number
  of processors. This describes the data better (mean error of the fitted products 2.2%
  instead of 3.5%), but it is not how the blocks run: about two fit on a processor at once.
  On the shapes kept for checking it makes no difference.
- The slowdown of cuBLAS with k is described, not explained.

## Does the model predict other shapes?

Yes, except where k is not close to a multiple of 32. There it exposed a weakness of the
library. The parameters were stored and the criteria written down (`docs/TASKS.md`) before
this check. Errors of the predicted times, relative to the measured ones:

| Held-out data | Jobs | Mean error | Largest | Within 10% |
|---|---|---|---|---|
| Products, 24 shapes, `fused` | 30253162, 30253383 | 1.5% | 6.6% | 24 of 24 |
| Products, 24 shapes, `unfused` | same | 1.6% | 10.4% | 23 of 24 |
| Whole DGEMM, 14 and 15 moduli, three backends | 30253385 | 1.2% | 6.9% | 48 of 48 |
| Whole DGEMM, 21 new shapes, three backends | 30262589, 30262590 | 7.7% | 41.4% | 48 of 63 |
| Native DGEMM, 21 new shapes | same | 2.9% | 7.6% | 21 of 21 |

The 14 and 15 moduli were measured at shapes that the fit has seen with 16.

**The target of 10% for every time was missed.** The 15 large errors are the three backends
at five shapes, k = 900, 1700, 1800, 3500 and 5000. All took 23 to 71% longer than
predicted, because the products take longer. The library rounded k up to a multiple of 16.
If the result is not also a multiple of 32, every backend is slow, cuBLAS included. Time of
the `fused` products at m = n = 2560, job 30262636:

| k | 1792 | 1800 | 1820 | 1840 | 1856 |
|---|---|---|---|---|---|
| Rounded up to 16 | 1792 | 1808 | 1824 | 1840 | 1856 |
| Remainder after slices of 64 | 0 | 16 | 32 | 48 | 0 |
| Time in ms | 0.815 | 1.264 | 0.888 | 1.281 | 0.840 |

The CUTLASS kernels take the incomplete slice first, so all later slices start at an address
shifted by the remainder. The likely reason for the cost is that GPU memory is read in
sectors of 32 bytes: with a shift of 16, a read touches one sector more. That cuBLAS works
the same way is a guess from the same pattern.

Which way of computing is faster (ties are times within 3%):

| Choice | Right, 21 new shapes | Always the same answer |
|---|---|---|
| `fused` or `unfused` | 21 of 21 | 21 |
| `fused` or native | 17 of 20 | 11 |
| `unfused` or native | 17 of 19 | 14 |
| `cublas` or native | 19 of 20 | 16 |

- `fused` also beats `unfused` in the products of all 24 other shapes. So the target of 90%
  is met, but it needs no model. The choice against native does: the model is right in 53
  of 59 cases, against 41 without it.
- All six wrong picks are at the slow values of k. They are only three shapes, because the
  three contests share the same shapes and native times. 17 of 20 for `fused` is therefore
  the fairest single number.
- What fusion saves is predicted within 4 percentage points at every shape, the slow ones
  included.

**After the fix.** The library now rounds k up to a multiple of 64, using the zeros that
already follow the residues. Total time of `fused` in ms, jobs 30262589 and 30262590 before,
30262697 and 30262698 after:

| Shape | n = 1700, k = 1700 | n = 2560, k = 1800 | n = 2560, k = 3500 | n = 5000, k = 5000 | n = 10240, k = 900 |
|---|---|---|---|---|---|
| Before | 0.840 | 1.701 | 3.038 | 15.335 | 13.540 |
| After | 0.658 | 1.287 | 2.129 | 10.248 | 10.780 |
| Native | 0.593 | 1.359 | 2.675 | 13.875 | 10.363 |

- `fused` is now faster than native DGEMM at three of these shapes, where it was slower.
- With the same parameters as before, all 63 emulated times are within 5.2% and all 21 native
  ones within 7.9%. The model picks the faster way in all 79 cases that are not ties.
- This second check is not independent, because the first one led to the fix. The first
  one is the result of the test.
- Earlier results are not affected: they all use multiples of 64.

## Does it matter which kernel variant is used?

Little, as long as it is a good one. `tools/gen_kernel_variants.py` generates six, which
differ in tile shape and pipeline stages. All pass the bit-exact tests and none spills
registers. Extra time of the fused products over the best variant, jobs 30253160 and
30253161:

| Variant | n = 512, k = 512 | n = 1024, k = 1024 | n = 4096, k = 4096 | n = 16384, k = 16384 | n = 8192, k = 256 | n = 8192, k = 1024 | n = 8192, k = 16384 |
|---|---|---|---|---|---|---|---|
| 128x128x64-p5-s8 | 0% | 1% | 1% | 4% | 2% | 1% | 2% |
| 128x256x64-p3-s8 | 29% | 11% | 3% | 0% | 34% | 17% | 0% |
| 128x256x64-p6-s8 | 34% | 15% | 4% | 5% | 41% | 21% | 2% |
| 256x128x64-p5-s8 | 20% | 4% | 0% | 0% | 18% | 10% | 1% |
| 64x128x64-p3-s8 | 7% | 11% | 16% | 31% | 0% | 7% | 30% |
| 128x128x64-p3-s8 | 2% | 0% | 0% | 3% | 0% | 0% | 2% |

Names: tile M x N x K, `p` = pipeline stages, `s` = block swizzle.

- **128x128 tiles are the best choice for small k** and nearly the best everywhere. Two
  such blocks fit on one processor (SM), against one of the larger blocks.
- **Large tiles win for large k**, by up to 4%. The likely reason is that they reuse each
  loaded slice more often. 64x128 tiles load the most data and are up to 36% slower there.
- More pipeline stages hardly help: 6 instead of 3 with 128x256 tiles is mostly slower.

The library uses the best variant of the closest measured shape. Time saved by this on
the whole DGEMM, compared with 128x128x64-p5 for all shapes (job 30253384; differences
below about 0.6% are noise):

| Backend | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | n = 8192, k = 16384 |
|---|---|---|---|---|---|---|---|
| `unfused` | +0.3% | -0.4% | -0.1% | +0.5% | +3.1% | -0.5% | +2.9% |
| `fused` | +0.6% | -0.6% | -0.1% | +1.7% | +2.7% | +1.2% | +2.7% |

**How the selection was made.** The first rule took the fastest fused kernel wherever it
was more than 1% faster than 128x128x64-p5. Twelve shapes that were not used for tuning
(job 30253162) showed two problems. One choice that had won by 0.3% was 4.3% slower than
the best on a neighbouring shape. And `unfused`, which has to use the same variant, was up
to 6.3% slower than it could be, so fusion would have looked better than it is. The final
rule therefore also requires that `unfused` gets at most 1% slower. On twelve more shapes
(job 30253383) the selected variant is at most 1.5% slower than the best one for `fused`
and 1.8% for `unfused`.

## What does fusion save?

Memory traffic in bytes per output element, m = n = 8192, k = 1024 (job 30250954):

| Kernel | DRAM read | DRAM written | L2 read | L2 written | Spill instructions |
|---|---|---|---|---|---|
| `cublas` GEMM | 1.12 | 3.72 | 24.00 | 4.00 | 0 |
| `unfused` GEMM | 1.12 | 3.72 | 16.00 | 4.00 | 0 |
| Reduction, needed by both | 4.00 | 0.91 | 4.00 | 1.00 | 0 |
| `fused` GEMM | 0.34 | 0.79 | 16.00 | 1.00 | 0 |

For products and reduction together, fusion lowers the DRAM traffic from 9.8 to 1.1 bytes for
each entry and modulus. This is the best case: at k = 8192 it is 20.2 to 12.2 bytes, because
reading the inputs takes a larger share. A small part of the saving, 0.8 bytes at k = 1024,
is that the fused kernel also reads less. The likely reason is that INT32 results no longer
push the inputs out of the cache.

DRAM writes are slightly below L2 writes because some data is still in the cache when
a kernel ends. The Tensor Cores are busy 92% of the time in the fused kernel at
k = 8192, 91% in the unfused one and 71% in cuBLAS.

Time for one modulus against the prediction: [docs/PREDICTION.md](../docs/PREDICTION.md).

## Is a CUTLASS multiply loop as fast as cuBLAS?

Yes. It is about equal at n = 1024 and faster from n = 2048 on. All six kernels
match cuBLAS bit for bit on every timed shape and on sums close to the INT32
limit. Rates in TOPS, job 30250563, m = n:

| Kernel | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | n = 8192, k = 1024 |
|---|---|---|---|---|---|---|---|
| cuBLAS | 91 | 261 | 395 | 414 | 404 | 163 | 324 |
| 128x256x64, 3 stages, no swizzle (CUTLASS default shape) | 67 | 225 | 447 | 515 | 528 | 162 | 328 |
| 128x256x64, 3 stages, swizzle 8 | 67 | 226 | 450 | 525 | 546 | 159 | 342 |
| 128x128x64, 5 stages, swizzle 8 | 91 | 280 | 455 | 522 | 535 | 177 | 367 |

- cuBLAS was measured in turns with the other kernels on a GPU at its power
  limit. Measured without them (job 30233409) it reached 431 TOPS at n = 8192
  and 422 at n = 16384, still below the CUTLASS kernels.
- Asking cuBLAS for the transposed product does not change its speed. Why cuBLAS
  is slower here is not known. One clue: it reads 1.5 times as much from the L2 cache as
  the 128x128 CUTLASS kernel (table above), as a kernel with smaller tiles would.
- More cuBLAS workspace does not help. With the default, 32 MiB and 256 MiB it
  reaches 419.7 TOPS each at n = 8192, against 520 for 128x128x64 (job 30252010).
- CUTLASS computes the output step in `float` by default. That is exact only up
  to 2^24 and gave wrong sums for large entries, so these kernels use `int32_t`.

## Does cuBLAS FP64 emulation run on A100?

Yes, with cuBLAS 13.5.1, the strategy "eager" and 8 GB of workspace. With 24 bits
the result differs from native DGEMM by up to 2.5e-9 relative to the largest
entry, far more than FP64 rounding, and the time changes with the number of
bits. A repeated native call is bit-identical.

| Rate in TFLOPS | n = 4096 | n = 8192 |
|---|---|---|
| Native DGEMM | 19.2 | 19.1 |
| Emulated, 24 bits | 25.4 | 30.4 |
| Emulated, 40 bits | 13.7 | 14.8 |
| Emulated, 55 bits | 10.6 | 11.2 |
| Bits chosen by cuBLAS ("dynamic") | 7.7 | 16.6 |

At n = 8192 the dynamic mode returned exactly the native result in every entry,
so it probably fell back to native FP64 there. That row is not evidence of
emulation. Default settings, without "eager" and the workspace, were not tested.
