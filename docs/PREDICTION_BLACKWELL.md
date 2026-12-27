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

---

# Comparison with published measurements (added afterwards)

Everything above this line is unchanged. Nothing was fitted again. The published values are
in [published_b200.csv](published_b200.csv), and this prints them next to the prediction:

```bash
python3 scripts/predict_blackwell.py tools/a100_model.json docs/published_b200.csv
```

## Outcome

**The target was met, but the match is partly luck, and small sizes were predicted badly.**

- **GEMMul8, n = 16384, 16 moduli: 137 TFLOPS predicted.** The 125 of the plan comes from
  version 1 of the [paper](https://arxiv.org/abs/2603.10634), so the error is 10%, within
  the 25% allowed. Version 2 reports 137, measured with CUDA 13.1 instead of 12.8 and with
  cuBLAS instead of cuBLASLt.
- **Two errors cancel there.** The products are faster than predicted, and the conversion
  of the inputs is four times slower.
- **Of all 25 shapes of GEMMul8, only 7 are inside the predicted range.** At n = 1024 the
  prediction is 4 to 5 times too fast.
- **The fused kernel was predicted 26 to 31% too fast** for n = 8192 and 16384, compared with
  EmuGEMM, and up to 90% too fast at n = 2048.
- **Native DGEMM** was predicted within 1% for n = 4096 to 16384, and within 9% at 2048.

## GEMMul8, all shapes

Fig. 6 of version 2, read from the plot (accurate to about 1 TFLOPS: the reading gives 137.1
where the text says 137). TFLOPS published / predicted by the `cublas` model:

| m = n | k = 1024 | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|---|
| 1024 | 3.5 / 17 | 5.8 / 29 | 9.3 / 44 | 14 / 58 | 18 / 68 |
| 2048 | 12 / 34 | 19 / 54 | 30 / 74 | 41 / 90 | 51 / 98 |
| 4096 | 27 / 46 | 44 / 71 | 63 / 95 | 79 / 112 | 91 / 119 |
| 8192 | 42 / 51 | 66 / 79 | 93 / 107 | 110 / 125 | 120 / 132 |
| 16384 | 48 / 54 | 76 / 83 | 107 / 112 | 127 / 131 | 137 / 139 |

The predictions are for the `cublas` backend of this library. On the A100, GEMMul8 differs
from it by -2 to +12%, which cannot explain the gaps at small sizes.

## Where the time goes

The published shares of each step (Fig. 8, read from the plot) times the total time, against
the prediction, in ms:

| Step | n = k = 1024 | 4096 | 8192 | 16384 |
|---|---|---|---|---|
| Converting the inputs | 0.06 / 0.05 | 0.69 / 0.24 | 2.8 / 0.8 | 12.7 / 3.2 |
| Products | 0.36 / 0.04 | 1.03 / 0.87 | 5.7 / 6.7 | 46.4 / 54.7 |
| Reduction | 0.19 / 0.01 | 0.37 / 0.21 | 1.1 / 0.9 | 3.8 / 3.4 |
| Reconstruction | 0.01 / 0.02 | 0.11 / 0.11 | 0.4 / 0.4 | 1.3 / 1.7 |

- **Products at large n:** they run at 3.0 PFLOPS, 67% of the peak, which is also the rate
  the paper states. The prediction assumed 57%. The truth is close to the "same efficiency"
  rule (68% on the A100).
- **Converting the inputs does not follow the memory bandwidth.** The model scales the time
  of this library with it. Whether GEMMul8 converts in a slower way, or the B200 is limited
  by something else there, cannot be told from the paper.
- **Small sizes:** almost all the missing time is in the products and the reduction, which
  hold very little work there. Both run once for each modulus in GEMMul8, so a cost for
  each kernel start is the likely reason. The model has no such cost, because this library
  starts one kernel for all moduli. On the A100, GEMMul8 needs 0.26 ms at n = 1024 and on
  the B200 0.61 ms, so a small problem is slower there, not faster. The software versions
  and the host computers differ as well.

## Fused kernels

[EmuGEMM](https://arxiv.org/abs/2606.25453) (Fig. 5b) has a fused kernel for the B200. Its
rates include all steps. With 15 moduli, in TFLOPS:

| n = k | 2048 | 4096 | 8192 | 16384 |
|---|---|---|---|---|
| EmuGEMM-II, published | 40 | 90 | 147 | 165 |
| Predicted for a kernel like ours | 75 | 140 | 187 | 217 |

- The prediction assumed that a fused kernel reaches the same 89% of the peak as on the
  A100. EmuGEMM stays below that, so the table "Time saved by fusion" above is a limit for a
  very good kernel, not a forecast.
- EmuGEMM is 1.2 times as fast as GEMMul8 with 15 moduli (138 TFLOPS). This is not the
  effect of fusion alone, because the two differ in everything else as well. A comparison
  that isolates fusion, like the one here on the A100, was not found for Blackwell.

## cuBLAS

NVIDIA reports up to 147 TFLOPS on a GB200
([article](https://developer.nvidia.com/blog/faster-scientific-simulations-with-new-fp64-algorithms-in-nvidia-cublas/))
and up to 175 on a B200
([release notes of CUDA 13.4](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)).
Both are inside the range for 14 moduli, 131 to 194. This says little: neither source gives
the matrix size or the number of moduli.

## B300

No measurement of INT8 emulation on a B300 was found. The GEMMul8 paper lists 150 TOPS for
its INT8 peak, less than the 187.5 used here and just outside the assumed limits of 156 to
219. The central value of 9 TFLOPS is then more likely too high. The paper measures 61 to 65
TFLOPS with FP8 on a B200 and expects the same on a B300, which supports the
conclusion that FP8 is the better format there.

## What was learnt

- Scaling with published hardware figures works where the products or native DGEMM dominate,
  and fails where kernel starts do.
- One matching number proves little. The 25 shapes and the time of each step showed errors
  that the headline value hides.
