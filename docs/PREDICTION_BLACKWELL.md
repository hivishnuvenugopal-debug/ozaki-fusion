# How fast would this be on Blackwell?

A prediction, committed before it was compared with published measurements. Nothing here
was measured on a Blackwell GPU.

**It is not a blind prediction.** Two published values were known from the start of the
project and are in [PLAN.md](PLAN.md): GEMMul8 at 125 TFLOPS on a B200, and cuBLAS at up to
147 TFLOPS on a GB200. To keep them from steering the result, the rules below follow from
the limits of the hardware. Two choices remain: taking the mean of two assumptions, and
the margin of 10%. The rules were not changed after the first result was seen. Two
corrections were made then, which affect only the range of the B300: it may not exceed the
peak, and it includes the rounding of the published INT8 figure.

## Main results

- **B200:** 139 TFLOPS (115 to 171) at n = 16384 with 16 moduli, about 4 times native DGEMM.
- **B300:** 9 TFLOPS (6 to 14), although it is the newer GPU. Its INT8 units are 24 times
  slower than those of the B200, and slower than those of the A100. That is still about 8
  times native DGEMM, because FP64 is reduced even more. INT8 is the wrong format there: the
  published FP8 peak of the B300 is the same as that of the B200.
- **Fusion would save a larger share on a B200 than on an A100**, 13% instead of 9% at
  m = n = k = 8192, because INT8 has become 7.2 times faster and memory only 3.8 times. On
  a B300 it would hardly matter at that size.
- **GEMMul8 on a B200:** 137 TFLOPS (113 to 168) at n = 16384 with 16 moduli.

## Hardware figures

Dense operations and bandwidth for one GPU:

| | A100 80 GB | B200 | B300 |
|---|---|---|---|
| INT8, TOPS | 624 | 4500 | 187.5 (156 to 219) |
| FP64, TFLOPS | 19.5 | 37 | 1.25 |
| Memory, TB/s | 2.04 | 7.7 | 8 |

- B200: [Lenovo's product guide](https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu).
  [NVIDIA's HGX page](https://www.nvidia.com/en-us/data-center/hgx/) gives the same INT8 and
  FP64 for eight GPUs.
- B300: the HGX page lists 3 POPS INT8 with sparsity, so half of that without, and 10 TFLOPS
  FP64 for eight GPUs. The 3 is rounded and can mean 2.5 to 3.5. The bandwidth is an "up to"
  value from
  [NVIDIA's reference architecture](https://docs.nvidia.com/enterprise-reference-architectures/hgx-ai-factory/latest/components.html).

## Method

`scripts/predict_blackwell.py` takes the A100 model and scales each cost with the figure
that limits it: the steps around the products and the cost of output entries with memory
bandwidth, native DGEMM with FP64, and fixed costs not at all.

The multiply loop of cuBLAS reaches only 63% to 94% of the INT8 peak on the A100, and the
reason is unknown. Two assumptions give the limits:

1. Same efficiency: all of its time scales with the INT8 peak.
2. Limited by data supply: only the time needed at peak rate scales with INT8, the rest with
   memory bandwidth.

The central value is the mean of the two times. The range is 10% wider on both sides, the
error allowed for the model on the A100.

For GEMMul8, the prediction for the `cublas` backend is divided by 1.02, the ratio of the
two programs measured on the A100 at this shape (job 30253709).

## B200, `cublas` backend

TFLOPS, central value and range:

| n = k | 14 moduli | 15 moduli | 16 moduli | native |
|---|---|---|---|---|
| 1024 | 18.3 (16.6 to 20.2) | 17.9 (16.2 to 19.7) | 17.5 (15.8 to 19.3) | 25 (23 to 28) |
| 2048 | 59 (52 to 65) | 56 (50 to 63) | 54 (48 to 60) | 34 (31 to 37) |
| 4096 | 107 (93 to 123) | 101 (88 to 116) | 95 (83 to 109) | 35 (32 to 39) |
| 8192 | 141 (120 to 168) | 132 (112 to 157) | 125 (106 to 148) | 36 (33 to 39) |
| 16384 | 159 (131 to 194) | 148 (122 to 182) | 139 (115 to 171) | 36 (33 to 39) |

## B300, `cublas` backend

| n = k | 14 moduli | 15 moduli | 16 moduli | native |
|---|---|---|---|---|
| 1024 | 7.7 (6.1 to 9.6) | 7.3 (5.8 to 9.1) | 7.0 (5.5 to 8.7) | 1.2 (1.1 to 1.3) |
| 2048 | 10.5 (7.6 to 14.1) | 9.8 (7.1 to 13.3) | 9.3 (6.7 to 12.5) | 1.2 (1.1 to 1.3) |
| 4096 | 11.0 (7.6 to 15.6) | 10.3 (7.1 to 14.6) | 9.7 (6.7 to 13.7) | 1.2 (1.1 to 1.3) |
| 8192 | 10.9 (7.3 to 15.6) | 10.2 (6.8 to 14.6) | 9.5 (6.4 to 13.7) | 1.2 (1.1 to 1.3) |
| 16384 | 10.6 (6.9 to 15.6) | 9.9 (6.4 to 14.6) | 9.3 (6.0 to 13.7) | 1.2 (1.1 to 1.3) |

## Time saved by fusion

Time that a fused kernel would save over an unfused one, m = n = 8192, 16 moduli. The
kernels of this project do not run at this speed on Blackwell, which needs other
instructions. The table assumes kernels as good as those on the A100.

| k | A100 | B200 | B300 |
|---|---|---|---|
| 256 | 46% | 48% | 18 to 19% |
| 1024 | 33% | 38 to 39% | 6 to 7% |
| 4096 | 15% | 20 to 21% | 2% |
| 8192 | 9% | 13% | 1% |
| 16384 | 5% | 7 to 8% | 0% |

## What could be wrong

- **cuBLAS on Blackwell is different code.** It can be closer to the peak or further away.
- **Fixed costs were kept.** They decide the results at n = 1024 and 2048, so those rows are
  the least certain.
- **Power:** the A100 ran at its power limit for large sizes. Whether a B200 holds its peak
  rate there is unknown.
- **Two dies, a larger cache and the number of processors** are not in the model.
- **B300:** scaling and residues use some FP64 operations, which are slow there. They are
  counted as if memory were their only limit, so the small sizes may be too optimistic.

## How it will be judged

- GEMMul8 on a B200: the central value should be within 25% of 125 TFLOPS.
- The cuBLAS value is only a rough comparison. It is a different algorithm, or a different
  number of moduli, on a different variant of the GPU.
