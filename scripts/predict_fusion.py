#!/usr/bin/env python3
"""Predict the time of the three backends for one modulus, and compare.

Usage: predict_fusion.py CALIBRATION_CSV BASELINES_CSV [MEASURED_CSV ...]

The first, simple model of docs/PLAN.md. docs/PREDICTION.md shows what it got wrong, and
scripts/perf_model.py is the later one, which describes the whole DGEMM:

    time = 2 m n k / P  +  bytes written / BW_write  +  bytes read / BW_read

P is the rate of the multiply loop. It follows from two calibration points with
equal m and n: everything that does not grow with k cancels in the difference.
The bytes per output element are

    cublas, unfused   4 written (INT32), 4 read, 1 written (UINT8)
    fused             1 written

The bandwidths come from the baseline benchmark. Nothing else is fitted. In
particular, reading A and B, launching kernels and caches are not in the model.

CALIBRATION_CSV and MEASURED_CSV are written by bench_fusion. Without MEASURED_CSV
only the prediction is printed. Calibration points are marked with * in the
comparison, because the model has seen them.
"""

import csv
import sys

BYTES_WRITTEN = {"cublas": 5, "unfused": 5, "fused": 1}
BYTES_READ = {"cublas": 4, "unfused": 4, "fused": 0}
BACKENDS = list(BYTES_WRITTEN)
PREDICT_K = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)


def read_times(path):
    """Median time by (variant, m, n, k)."""
    with open(path, newline="") as f:
        return {(r["variant"], int(r["m"]), int(r["n"]), int(r["k"])):
                float(r["median_s"]) for r in csv.DictReader(f)}


def read_bandwidth(path):
    with open(path, newline="") as f:
        rates = {r["variant"]: float(r["rate"]) * 1e12 for r in csv.DictReader(f)
                 if r["unit"] == "TB/s"}
    return rates["mem-write"], rates["mem-read"]


class Model:
    def __init__(self, calibration, bandwidth):
        self.write, self.read = bandwidth
        shapes = sorted({key[1:] for key in calibration}, key=lambda s: s[2])
        if len(shapes) != 2 or shapes[0][:2] != shapes[1][:2]:
            sys.exit("the calibration needs two values of k at the same m and n")
        (m, n, k1), (_, _, k2) = shapes
        self.shapes = shapes
        self.rate = {b: 2 * m * n * (k2 - k1)
                     / (calibration[b, m, n, k2] - calibration[b, m, n, k1])
                     for b in BACKENDS}

    def fixed(self, backend):
        """Seconds per output element that do not depend on k."""
        return (BYTES_WRITTEN[backend] / self.write
                + BYTES_READ[backend] / self.read)

    def time(self, backend, m, n, k):
        return m * n * (2 * k / self.rate[backend] + self.fixed(backend))

    def crossover(self, other):
        """k below which `fused` wins, or None if it wins for every k."""
        slope = 2 / self.rate["fused"] - 2 / self.rate[other]
        if slope <= 0:
            return None
        return (self.fixed(other) - self.fixed("fused")) / slope


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    model = Model(read_times(sys.argv[1]), read_bandwidth(sys.argv[2]))
    m, n = model.shapes[0][:2]
    print(f"Calibrated at m = n = {m}, k = {model.shapes[0][2]} and "
          f"{model.shapes[1][2]}\n")
    for b in BACKENDS:
        print(f"P_{b} = {model.rate[b] / 1e12:.0f} TOPS")
    for other in ("cublas", "unfused"):
        k = model.crossover(other)
        print(f"k* against {other}: "
              + ("none, fused wins for every k" if k is None else f"{k:.0f}"))

    if len(sys.argv) == 3:
        print(f"\nPredicted time in ms at m = n = {m}, and time saved by fusion\n")
        print("| k | cublas | unfused | fused | saved against cublas "
              "| saved against unfused |\n|---|---|---|---|---|---|")
        for k in PREDICT_K:
            t = [model.time(b, m, n, k) for b in BACKENDS]
            print(f"| {k} | " + " | ".join(f"{x * 1e3:.3f}" for x in t)
                  + f" | {1 - t[2] / t[0]:.0%} | {1 - t[2] / t[1]:.0%} |")
        return

    print("\nMeasured time in ms (error of the prediction), and time saved by "
          "fusion: measured (predicted)\n")
    print("| m = n | k | cublas | unfused | fused | saved against cublas "
          "| saved against unfused |\n|---|---|---|---|---|---|---|")
    for path in sys.argv[3:]:
        times = read_times(path)
        for shape in dict.fromkeys(key[1:] for key in times):
            t = [times[(b, *shape)] for b in BACKENDS]
            p = [model.time(b, *shape) for b in BACKENDS]
            mark = "*" if shape in model.shapes else ""
            print(f"| {shape[0]} | {shape[2]}{mark} | "
                  + " | ".join(f"{x * 1e3:.3f} ({y / x - 1:+.0%})"
                               for x, y in zip(t, p))
                  + f" | {1 - t[2] / t[0]:.0%} ({1 - p[2] / p[0]:.0%})"
                  + f" | {1 - t[2] / t[1]:.0%} ({1 - p[2] / p[1]:.0%}) |")


if __name__ == "__main__":
    main()
