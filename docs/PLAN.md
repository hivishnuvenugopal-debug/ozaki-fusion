# When does kernel fusion pay off for FP64 emulation?

A CUTLASS implementation and performance model of Ozaki-II DGEMM on A100, with
predictions for Blackwell.

**Question:** Ozaki-II runs one INT8 GEMM per modulus. Reducing each result
inside the GEMM kernel ("fusion") avoids a round trip through GPU memory. For
which matrix shapes does that beat calling cuBLAS and reducing afterwards, and
can a simple model predict the answer?

## Existing work

Ozaki scheme II turns one DGEMM into N exact INT8 GEMMs, one per modulus, and
recovers the result with the Chinese Remainder Theorem (CRT). Fused kernels for
it already exist, including on Ampere:

| Work | What it does | Published A100 result |
|---|---|---|
| fp64-emu (github.com/CharlesCNorton/fp64-emu) | Fused `mma.sync` kernel with in-register reduction; picks it or cuBLAS by timing both | 19.62 TFLOPS at n=8192, 1.09x native; slower than native below that |
| GEMMul8 (arXiv 2508.03984) | cuBLAS INT8 GEMM per modulus, not fused | 24.5 TFLOPS at n=16384 with 14 moduli, about 1.4x native |
| cuozaki (github.com/MechaFauna-ai/cuozaki) | Custom `mma.sync` kernel for sm_80 and newer | None; RTX 5090 only |
| 26f_comp2 (github.com/dohun754/26f_comp2) | Reduction and CRT both inside the kernel | None; built for Turing (sm_75) |
| EmuGEMM (arXiv 2606.25453) | Fused kernels for Hopper and Blackwell | None |
| cuBLAS FP64 emulation | Ozaki-I, plus Ozaki-II from CUDA 13.4.2 | None found. The docs list 8.x as supported; fp64-emu reports it does not engage below Blackwell |

**What this project adds:** a controlled A100 comparison of fused and unfused
versions of the same pipeline, and a tested model of where fusion wins. The
fp64-emu A100 figure is compared with native DGEMM only, and does not say which
of its two paths ran. No earlier study of this kind was found in a search of
papers and public repositories in December 2026.

**What it does not claim:** a new algorithm, the first fused kernel, or a speed
record. The kernel here is written independently with CUTLASS; the projects
above are used only as references and benchmarks.

## Hypothesis (to be tested, not yet measured)

Per modulus, fusion saves 8 bytes of memory traffic per output element (INT32
write plus read). It loses if the custom multiply loop is less efficient than
cuBLAS. Setting the two equal gives a crossover in the inner dimension k:

    k* = 4 * P_int8 / (BW * (1/eff_fused - 1/eff_cublas))

Fusion should win for k < k*, whatever m and n are, once both are large. If the
custom loop is at least as efficient as cuBLAS, fusion should always win. The
formula ignores launch cost and L2 cache hits, which matter for small outputs.

Expected size of the effect, assuming 80% of INT8 peak and 85% of 2.0 TB/s HBM
bandwidth:

| n = k | INT8 GEMM | INT32 round trip | Share fusion can remove |
|---|---|---|---|
| 2048 | 0.034 ms | 0.020 ms | 36% |
| 4096 | 0.275 ms | 0.079 ms | 22% |
| 8192 | 2.20 ms | 0.32 ms | 13% |
| 16384 | 17.6 ms | 1.26 ms | 7% |

The share covers only the GEMM and reduction phases, so the end-to-end gain is
smaller. The key experiment fixes m = n and sweeps k, as in the low-k trailing
updates of LU and Cholesky. Native DGEMM may still be fastest at small k on
A100; that is reported as well. The hard ceiling with 15 moduli is
624/15 = 41.6 TFLOPS.

Bits kept per operand at n=16384: 47.4 with 14 moduli, 51.2 with 15, 55.0 with
16. The default is 16; 14 and 15 are the faster settings.

## Pipeline

1. **Scale and reduce:** FP64 to N INT8 residue matrices, power-of-two scaling
   per row of A and column of B (Cauchy-Schwarz bound, "fast" mode).
2. **Multiply:** N exact INT8 GEMMs with INT32 accumulation, k < 2^17.
   - Backend `cublas`: `cublasGemmEx`, then a separate mod kernel.
   - Backend `fused`: CUTLASS kernel whose epilogue reduces mod m in registers
     and writes UINT8.
3. **Reconstruct:** CRT in exact multi-word integer arithmetic, one rounding to
   FP64, inverse scaling, alpha/beta. Exact arithmetic lets the final result be
   compared with the reference bit for bit (alpha = 1, beta = 0). Both backends
   share this step, so its cost does not affect which one is faster.

Scope: real DGEMM, column-major, single GPU, finite inputs. NaN/Inf are detected
and sent to native DGEMM.

## Five days, 4 to 5 hours each

### Day 1: exact reference and baselines
- CMake build and Slurm scripts for Levante; pin CUDA and CUTLASS versions.
- Python reference of the full scheme with big integers, plus the CRT table generator.
- Benchmark harness: native DGEMM, raw `cublasGemmEx` INT8, HBM bandwidth.
- Small inline-PTX `mma.sync` loop that measures the real INT8 ceiling.
- Check whether cuBLAS FP64 emulation engages on A100 (output or timing differs
  from native).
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
- **Decision point:** measure eff_fused and compute k*. If k* is below 1024, use
  the start of Day 4 to tune the multiply loop. Report the result either way.

### Day 4: tuning, comparison and accuracy
- Python generator that emits kernel variants (tile shape, pipeline stages) and
  a script that picks the best per size. Limit: 6 variants.
- Key experiment: fused against unfused over a k sweep at fixed m = n.
- Same-GPU comparison with fp64-emu (each path pinned), GEMMul8, native DGEMM,
  and cuBLAS emulation if it engages.
- Accuracy against N = 13 to 18 and exponent spread phi = 0 to 4, including the
  cases that fail.
- **Done when:** all plots come from one command.

### Day 5: Blackwell prediction and write-up
- Model: `T = N*2mnk/(eff*P_int8) + bytes/BW + T_fp64 + T_launch`, fitted on A100.
- Compare predicted and measured crossover k* on A100.
- Predict B200, then compare with published values that were not used in the
  fit: GEMMul8 at 125 TFLOPS (B200, n=16384, 16 moduli) and cuBLAS at up to
  147 TFLOPS (GB200).
- Report B200 and B300 separately. B300 has much lower INT8 throughput, so
  INT8 emulation behaves differently there.
- README with the main plot first, then method, results, limits and credit to
  earlier work.
- **Optional:** run the `cublas` backend on a rented B200 and add measured points.

## If time runs short, cut in this order
1. Blackwell run
2. Kernel variants beyond 3
3. alpha/beta benchmarks (keep the tests)
4. cuBLAS emulation comparison

Do not cut the bit-exact tests, the k sweep, the fp64-emu and GEMMul8
comparisons, or the phase breakdown.

## Known risks
- **cuBLAS INT8 is hard to beat.** Fusion saves memory traffic, but a slower
  multiply loop can cancel that. Day 3 measures this directly.
- **A100 is a hard target.** Its native FP64 is fast, so emulation may gain
  little or nothing end to end. The fusion question can still be answered.
- **External builds.** fp64-emu needs PyTorch. Prepare that environment before
  Day 4.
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
- fp64-emu, cuozaki and 26f_comp2 (GitHub, linked above)
- cuBLAS documentation, floating point emulation section
- NVIDIA blog, Nov 2026, "Faster Scientific Simulations with New FP64 Algorithms in NVIDIA cuBLAS"
