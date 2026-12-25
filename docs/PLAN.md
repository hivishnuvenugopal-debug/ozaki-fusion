# Fused Ozaki-II DGEMM kernels for NVIDIA Ampere

**Question:** how much of the cost of emulating FP64 matrix multiplication on
INT8 Tensor Cores can be removed by doing the modular reduction inside the GEMM
kernel, and what does the A100 result predict for Blackwell?

## Why this project

Ozaki scheme II turns one DGEMM into N exact INT8 GEMMs, one per modulus, and
recovers the result with the Chinese Remainder Theorem.

| Existing work | What it does | What it leaves open |
|---|---|---|
| GEMMul8 (arXiv 2508.03984) | Calls cuBLAS INT8 GEMM per modulus. 24.5 TFLOPS on A100 at n=16384, 14 moduli, about 1.4x native | Each INT32 product goes out to HBM and back before reduction |
| cuBLAS, CUDA 13.4.2 | Ozaki-II built in, published for GB200, RTX PRO 6000 and Rubin | Closed source |
| EmuGEMM (arXiv 2606.25453) | Fuses the reduction into the kernel | Hopper and Blackwell only; authors leave other architectures open |

This project builds the fused kernel for Ampere (`mma.sync`, CUTLASS). It does
not claim a new algorithm.

## Expected gain (to be tested, not yet measured)

Per modulus, assuming 80% of INT8 peak and 85% of 2.0 TB/s HBM bandwidth:

| n | INT8 GEMM | INT32 round trip | Share fusion can remove |
|---|---|---|---|
| 2048 | 0.034 ms | 0.020 ms | 36% |
| 4096 | 0.275 ms | 0.079 ms | 22% |
| 8192 | 2.20 ms | 0.32 ms | 13% |
| 16384 | 17.6 ms | 1.26 ms | 7% |

The target is therefore n = 2048 to 8192. The share covers only the GEMM and
reduction phases, so the end-to-end gain will be smaller. The hard ceiling on
A100 with 15 moduli is 624/15 = 41.6 TFLOPS.

Bits kept per operand at n=16384: 47.4 with 14 moduli, 51.2 with 15, 55.0 with
16. The default is 16; 14 and 15 are the faster settings.

## Pipeline

1. **Scale and reduce:** FP64 to N INT8 residue matrices, power-of-two scaling
   per row of A and column of B (Cauchy-Schwarz bound, "fast" mode).
2. **Multiply:** N exact INT8 GEMMs with INT32 accumulation, k < 2^17.
   - Backend `cublas`: `cublasGemmEx`, then a separate mod kernel.
   - Backend `fused`: CUTLASS kernel whose epilogue reduces mod m in registers
     and writes UINT8.
3. **Reconstruct:** CRT in double-double, inverse scaling, alpha/beta.

Scope: real DGEMM, column-major, single GPU, finite inputs. NaN/Inf are detected
and sent to native DGEMM.

## Five days, 4 to 5 hours each

### Day 1: exact reference and baselines
- CMake build and Slurm scripts for Levante; pin CUDA and CUTLASS versions.
- Python reference of the full scheme with big integers, plus the CRT table generator.
- Benchmark harness: native DGEMM, raw `cublasGemmEx` INT8, HBM bandwidth.
- Small inline-PTX `mma.sync` loop that measures the real INT8 ceiling.
- **Done when:** the reference matches exact integer products, and the measured
  A100 numbers replace the assumptions in the table above.

### Day 2: complete DGEMM on the cuBLAS backend
- CUDA kernels for scaling, residues, mod reduction and CRT.
- Tests: bit-exact residues and integer product against the reference; FP64
  error against a high-precision result; rectangular sizes; alpha/beta.
- Timing per phase.
- **Done when:** all tests pass and the phase breakdown exists. This is already
  a usable project if later days slip.

### Day 3: the fused kernel
- CUTLASS INT8 GEMM for SM80 with a custom output operator: Barrett reduction of
  the INT32 accumulator, UINT8 store.
- Bit-exact comparison with the Day 2 backend for every modulus.
- Nsight Compute: check Tensor Core use, HBM traffic and register spills.
- **Decision point:** if the fused kernel is slower than cuBLAS plus mod at
  n=4096, use Day 4 to tune it and report the result either way.

### Day 4: kernel generation, tuning and accuracy
- Python generator that emits kernel variants (tile shape, pipeline stages) and
  a script that picks the best per size. Limit: about 12 variants.
- Accuracy against N = 13 to 18 and exponent spread phi = 0 to 4, including the
  cases that fail.
- Same-node comparison with GEMMul8 and native DGEMM, n = 1024 to 16384.
- **Done when:** the throughput, accuracy and breakdown plots come from one command.

### Day 5: Blackwell prediction and write-up
- Model: `T = N*2mnk/(eff*P_int8) + bytes/BW + T_fp64 + T_launch`, fitted on A100.
- Predict B200, then compare with published values that were not used in the
  fit: GEMMul8 at 125 TFLOPS (B200, n=16384, 16 moduli) and cuBLAS at up to
  147 TFLOPS (GB200).
- Report B200 and B300 separately. B300 has much lower INT8 throughput, so
  INT8 emulation behaves differently there.
- README with the main plot first, then method, results and limits.
- **Optional:** run the `cublas` backend on a rented B200 and add measured points.

## If time runs short, cut in this order
1. Blackwell run
2. Extra kernel variants beyond 3 or 4
3. alpha/beta and rectangular benchmarks (keep the tests)

Do not cut the bit-exact tests, the GEMMul8 comparison or the phase breakdown.

## Known risks
- **cuBLAS INT8 is hard to beat.** Fusion saves memory traffic, but a slower
  multiply loop can cancel that. Day 3 measures this directly.
- **Ampere kernels do not carry over to Blackwell.** Blackwell needs
  `tcgen05.mma`. The Blackwell run uses the cuBLAS backend; a fused Blackwell
  kernel is future work.
- **GPU queue.** `gpu-devel` allows 30-minute jobs on 40 GB A100s, enough for
  development. Final numbers come from the `gpu` partition (80 GB), always on
  the same GPU type.

## References
- Ozaki et al. 2012, error-free transformation of matrix multiplication
- Uchino et al. 2025, Ozaki scheme on integer matrix units (IJHPCA 39(3))
- Ozaki, Uchino, Imamura, Ozaki Scheme II (arXiv 2504.08009)
- GEMMul8 (arXiv 2508.03984); FP8 variant and B200 data (arXiv 2603.10634)
- EmuGEMM (arXiv 2606.25453)
- NVIDIA blog, Nov 2026, "Faster Scientific Simulations with New FP64 Algorithms in NVIDIA cuBLAS"
