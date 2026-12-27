# Where will fusion win? Prediction before the measurement

Written down and committed before the sweep over k was run, so that the model can
be wrong. The last section, added afterwards, compares it with the measurement.
Everything above that section is unchanged.

## What was known

Only two values of k were timed with all three backends: 1024 and 4096, at
m = n = 8192 (job 30250955). Bandwidths come from the Day 1 baselines. The model is
the one of [PLAN.md](PLAN.md), implemented in `scripts/predict_fusion.py`:

    time = 2 m n k / P  +  bytes written / BW_write  +  bytes read / BW_read

| Backend | P, rate of the multiply loop | Bytes per output element |
|---|---|---|
| `cublas` | 460 TOPS | 5 written, 4 read |
| `unfused` | 566 TOPS | 5 written, 4 read |
| `fused` | 552 TOPS | 1 written |

## Prediction

- **Against `cublas`:** no crossover. The fused kernel wins for every k, because its
  multiply loop is also faster.
- **Against `unfused`:** crossover at k* = 50,000. This number is fragile. It comes
  from a difference of 2.5% between two rates that should be equal, since both
  kernels run the same loop. If they are equal, there is no crossover. Beyond
  k = 16384 a tie is therefore the honest expectation.
- **Size of the gain,** for one modulus at m = n = 8192, in ms:

| k | cublas | unfused | fused | saved against cublas | saved against unfused |
|---|---|---|---|---|---|
| 256 | 0.404 | 0.390 | 0.098 | 76% | 75% |
| 512 | 0.479 | 0.451 | 0.161 | 66% | 64% |
| 1024 | 0.628 | 0.572 | 0.285 | 55% | 50% |
| 2048 | 0.927 | 0.815 | 0.534 | 42% | 35% |
| 4096 | 1.524 | 1.301 | 1.032 | 32% | 21% |
| 8192 | 2.719 | 2.272 | 2.027 | 25% | 11% |
| 16384 | 5.109 | 4.215 | 4.018 | 21% | 5% |
| 32768 | 9.889 | 8.100 | 7.999 | 19% | 1% |
| 65536 | 19.449 | 15.870 | 15.962 | 18% | -1% |

## Weakness that is already visible

The model gives 0.285 ms for the fused kernel at k = 1024, but 0.341 ms was measured.
Some fixed cost is missing. At smaller k the gain will probably be smaller than
predicted.

## Decision for Day 4 (task 3.8)

The multiply loop needs no tuning before the key experiment: there is no crossover
against cuBLAS, so the limit of k* = 1024 does not apply.

---

# Comparison with the measurement (added after the sweep)

Job 30250984. Times are for one modulus in ms, with the error of the prediction in
brackets. The last two columns are the time saved by fusion, measured and
(predicted). The two values of k marked * were used for the calibration.

| m = n | k | cublas | unfused | fused | saved against cublas | saved against unfused |
|---|---|---|---|---|---|---|
| 1024 | 1024 | 0.028 (-65%) | 0.028 (-68%) | 0.024 (-82%) | 15% (55%) | 13% (50%) |
| 2048 | 2048 | 0.077 (-25%) | 0.071 (-28%) | 0.061 (-45%) | 22% (42%) | 14% (35%) |
| 4096 | 4096 | 0.403 (-5%) | 0.352 (-8%) | 0.294 (-12%) | 27% (32%) | 16% (21%) |
| 16384 | 16384 | 22.680 (-10%) | 17.137 (-2%) | 16.289 (-1%) | 28% (21%) | 5% (5%) |
| 8192 | 256 | 0.423 (-4%) | 0.403 (-3%) | 0.165 (-40%) | 61% (76%) | 59% (75%) |
| 8192 | 512 | 0.493 (-3%) | 0.450 (+0%) | 0.224 (-28%) | 55% (66%) | 50% (64%) |
| 8192 | 1024* | 0.630 (-0%) | 0.576 (-1%) | 0.344 (-17%) | 45% (55%) | 40% (50%) |
| 8192 | 2048 | 0.908 (+2%) | 0.817 (-0%) | 0.597 (-11%) | 34% (42%) | 27% (35%) |
| 8192 | 4096* | 1.523 (+0%) | 1.305 (-0%) | 1.090 (-5%) | 28% (32%) | 16% (21%) |
| 8192 | 8192 | 2.842 (-4%) | 2.301 (-1%) | 2.089 (-3%) | 27% (25%) | 9% (11%) |
| 8192 | 16384 | 5.781 (-12%) | 4.313 (-2%) | 4.095 (-2%) | 29% (21%) | 5% (5%) |
| 8192 | 32768 | 11.824 (-16%) | 8.353 (-3%) | 8.149 (-2%) | 31% (19%) | 2% (1%) |
| 8192 | 65536 | 25.574 (-24%) | 24.124 (-34%) | 24.541 (-35%) | 4% (18%) | -2% (-1%) |

**What the model got right**

- The fused kernel beats `cublas` at every shape measured.
- It beats `unfused` up to k = 32768, and the gain shrinks as k grows. At k = 65536
  `unfused` is ahead by 1.7%, on the predicted side of k* = 50,000.
- For k from 1024 to 32768 at m = n = 8192, the times of `unfused` are within 3%,
  and those of `fused` within 5% except at k = 1024 (17%) and 2048 (11%).

**What it got wrong**

- **The gain at small k is too large**, as expected: 75% predicted and 59% measured
  at k = 256. The fused kernel has a fixed cost of about 0.06 ms that the model lacks.
- **The saving is smaller than 8 bytes per element suggest**: 0.20 to 0.24 ms for all
  k up to 32768, against 0.29 ms predicted. About 90% of it is the separate reduction
  that is no longer needed. Writing 1 byte instead of 4 from the GEMM itself saves only
  about 0.02 ms, although the profile confirms the lower traffic.
- **All three backends are much slower at k = 65536** than the model says (24 to 35%).
  Something else limits them there, and the cause was not investigated. The
  crossover between 32768 and 65536 may come from this and not from the reason in the
  model, so it does not confirm the value of k*.
- **`cublas` gets slower with k**, which one constant rate cannot describe (error 16%
  at k = 32768).
- **Small outputs do not fit at all** (n = 1024: errors of 65 to 82%), because
  starting a kernel is not in the model.

These gaps are the input for the full model on Day 5.

# The crossover in the finished library (Day 5)

The library has changed since: all moduli run in one launch, and the kernel is chosen by
shape. Total time of a DGEMM with 16 moduli at m = n = 8192, job 30262891 (30253384 for
k = 256 to 8192). The two backends took turns on the same GPU, 10 times each.

| k | unfused, ms | fused, ms | Saved by fusion | Products alone: fused against unfused |
|---|---|---|---|---|
| 256 | 7.83 | 4.01 | 49% | -21% |
| 1024 | 10.80 | 7.11 | 34% | -9% |
| 4096 | 23.87 | 20.40 | 15% | -1.5% |
| 8192 | 41.05 | 37.18 | 9.4% | -2.1% |
| 16384 | 74.39 | 70.93 | 4.7% | -0.5% |
| 24576 | 108.58 | 105.42 | 2.9% | +0.5% |
| 32768 | 143.38 | 139.61 | 2.6% | +0.9% |
| 49152 | 210.92 | 209.07 | 0.9% | +1.0% |
| 65536 | 343.34 | 345.19 | -0.5%, tie | +2.0% |

- **There is no crossover that matters.** Fusion saves less and less as k grows: below 3%
  from k = 24576 on. Up to k = 49152 the slowest run of `fused` is still faster than the
  fastest of `unfused`. At 65536 the ranges overlap, which is a tie.
- **The sign changes between 49152 and 65536, where k* = 50,000 was predicted. This does
  not confirm the model.** The difference at 65536 is a tie, and the prediction called
  the number fragile.
- The premise of a slightly slower fused loop holds at large k: its products take about 1%
  longer from k = 24576 on. The fixed saving of about 3 ms still outweighs that at 49152.
- The Day 5 model gives both kernels the same loop, so it predicts no crossover at all. This
  is right for the whole range it was fitted to, k up to 16384.
- Against `cublas`, the predicted "no crossover" holds up to 65536. `fused` takes 23 to 32%
  less time from k = 16384 on.
- Emulated times jump at k = 65536. The CUTLASS products take 25% longer per unit of k than
  at 49152, those of cuBLAS 9%. Native DGEMM does not change. The cause is still unknown.
