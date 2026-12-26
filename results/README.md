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
