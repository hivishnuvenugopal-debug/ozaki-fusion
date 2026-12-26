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
| 30252157 | This library, GEMMul8 and fp64-emu on the same matrices (`bench_compare`), with the error of each result in `accuracy.csv` |
| 30252009 | The benchmark that comes with fp64-emu, unchanged (`scripts/run_fp64_emu_benchmark.sh`) |
| 30252010 | `bench_int8_gemm` again, with cuBLAS also given 32 and 256 MiB of workspace |

## How does this library compare with GEMMul8 and fp64-emu?

It is the fastest of the three from n = 4096 on. GEMMul8 is faster at n = 1024 and
2048, where native DGEMM is faster than all of them. Rates in TFLOPS, job 30252157,
m = n; 16 moduli unless stated otherwise:

| Variant | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | k = 1024 | k = 4096 |
|---|---|---|---|---|---|---|---|---|
| Native DGEMM | 15.5 | 17.8 | 18.9 | 18.9 | 18.8 | 16.8 | 18.8 | 18.8 |
| This library, `fused` | 4.3 | 11.1 | 20.2 | 26.1 | 29.2 | 5.2 | 13.9 | 23.3 |
| GEMMul8, fast mode | 8.2 | 14.4 | 19.4 | 22.4 | 23.1 | 4.9 | 12.9 | 20.6 |
| fp64-emu, A transposed beforehand | 4.8 | 10.6 | 16.6 | 20.9 | 22.8 | 3.5 | 10.1 | 18.2 |
| fp64-emu, standard layout | 4.5 | 8.5 | 13.2 | 16.8 | 19.1 | 3.0 | 8.2 | 14.4 |
| This library, `fused`, 14 moduli | 4.6 | 12.2 | 22.5 | 29.4 | 33.2 | 5.6 | 15.3 | 26.0 |
| GEMMul8, fast mode, 14 moduli | 9.2 | 16.1 | 21.9 | 25.5 | 26.3 | 5.4 | 14.5 | 23.4 |

- All variants use the same input memory, cuBLAS 13.3 and timing code. fp64-emu
  chooses its path itself, except for the standard layout at n = 16384 (see below).
- GEMMul8 runs in the mode its authors recommend for most cases, with the cuBLAS
  workspace they recommend. They suggest 14 or 15 moduli.
- **Small sizes.** At n = 1024, the steps of this library outside the INT8 products
  (scaling, residues, reconstruction) take 0.29 ms (job 30251041). GEMMul8 needs
  0.26 ms for the whole call. These steps, not the products, are therefore what has
  to improve first.
- **Accuracy.** With 16 moduli, all three libraries have the same error in every
  shape, and so do this library and GEMMul8 with 14 or 15. fp64-emu with 15 has a
  larger error at n = 16384 (1.1e-17 against 3.0e-18). Largest error of 256 sampled entries, relative to |A| |B|, over all
  shapes: native 2.6e-16, 14 moduli 3.1e-16, 15 and 16 moduli 1.5e-17. This is for
  uniform random entries; entries with widely spread exponents are a separate study.

**fp64-emu with each path pinned**, in TFLOPS, 16 moduli:

| Path | n = k = 1024 | 2048 | 4096 | 8192 | 16384 | n = 8192, k = 256 | k = 1024 | k = 4096 |
|---|---|---|---|---|---|---|---|---|
| Fused, A transposed beforehand | 4.8 | 8.7 | 13.3 | 17.0 | 19.2 | 3.0 | 8.2 | 14.5 |
| cuBLAS, A transposed beforehand | 4.4 | 10.6 | 16.6 | 21.1 | 22.8 | 3.5 | 10.1 | 18.3 |
| Fused, standard layout | 4.5 | 8.5 | 13.0 | 16.6 | 19.1 | 3.0 | 8.2 | 14.4 |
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

## What does fusion save?

Memory traffic in bytes per output element, m = n = 8192, k = 1024 (job 30250954):

| Kernel | DRAM read | DRAM written | L2 read | L2 written | Spill instructions |
|---|---|---|---|---|---|
| `cublas` GEMM | 1.12 | 3.72 | 24.00 | 4.00 | 0 |
| `unfused` GEMM | 1.12 | 3.72 | 16.00 | 4.00 | 0 |
| Reduction, needed by both | 4.00 | 0.91 | 4.00 | 1.00 | 0 |
| `fused` GEMM | 0.34 | 0.79 | 16.00 | 1.00 | 0 |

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
  is slower here is not known.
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
