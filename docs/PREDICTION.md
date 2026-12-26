# Where will fusion win? Prediction before the measurement

Written down and committed before the sweep over k was run, so that the model can
be wrong. The comparison with the measurement is added in a later commit.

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
