# Raw benchmark results

One directory per Slurm job. `provenance.txt` holds the commit, tool versions
and GPU state; each CSV row also names the GPU and commit. Files are never edited.

| Job | Content |
|---|---|
| 30233409, 30233410 | A100 80 GB baselines (`bench_baselines`): native DGEMM, cuBLAS INT8, memory bandwidth. Same program on two different GPUs |
| 30233509 | INT8 Tensor Core ceiling (`bench_mma_peak`): `w` = warps per block, `c` = independent sums per warp |
| 30233550 | FP64 emulation built into cuBLAS (`bench_cublas_emulation`) against native DGEMM, for several bit counts |
| 30242347 | Emulated against native DGEMM (`bench_dgemm`), n = 1024 to 16384, with the time of each phase in `phases.csv` |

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
