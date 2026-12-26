#!/usr/bin/env python3
"""Select the fastest kernel variant for each shape measured by bench_variants.

Usage: tune_kernels.py VARIANTS_CSV...            write tools/tuned_kernels.csv
       tune_kernels.py --check VARIANTS_CSV...    judge the stored selection

Several files are taken together; no shape may occur in more than one.

Both CUTLASS backends use the same variant, so that they differ in fusion alone. The
fused one decides, but a variant that slows the unfused one down is not accepted:
fusion would then seem to save more than it does. "loss" in the report is how much
slower a backend is than with the variant that suits it best.

--check needs measurements of other shapes than those used for tuning. For each it shows
how much slower the selected variant is than the best one. Shapes from the tuning run
would only show that the script can find a minimum.
"""

import csv
import sys
from math import hypot, log2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gen_kernel_variants as generator  # noqa: E402  (needs the path set above)

# To replace the first variant, another one must make the fused backend faster by more
# than this, and the unfused one slower by at most this. Smaller differences are of the
# size that separates two runs or two GPUs.
MARGIN = 0.01


def read_times(paths):
    """{(mn, k): {backend: {variant: median time in seconds}}}"""
    shapes = {}
    for path in paths:
        measured = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                backend, variant = r["variant"].split(":")
                shape = measured.setdefault((int(r["n"]), int(r["k"])), {})
                shape.setdefault(backend, {})[variant] = float(r["median_s"])
        # Times from different runs must not be compared with each other.
        if set(measured) & set(shapes):
            sys.exit(f"{path}: a shape is also in another file")
        shapes.update(measured)
    return shapes


def choose(fused, unfused, default):
    """The best variant for one shape from the times of both backends."""
    accepted = [v for v in fused
                if fused[v] < (1 - MARGIN) * fused[default]
                and unfused[v] <= (1 + MARGIN) * unfused[default]]
    return min(accepted, key=fused.get, default=default)


def select(tuned, mn, k):
    """The same rule as select_kernel_variant in ozgemm/kernel_variants.h."""
    return min(tuned, key=lambda t: hypot(log2(mn / t[0]), log2(k / t[1])))[2]


def loss(times, chosen):
    """How much longer the chosen variant takes than the fastest, in percent."""
    return 100 * (times[chosen] / min(times.values()) - 1)


def report(shapes, selection, default):
    """Print one line per shape. Returns the largest loss of each backend."""
    print(f"{'mn':>6} {'k':>6}  {'selected':<18} {'gain over first':>15} "
          f"{'loss: fused':>12} {'unfused':>8}  fastest")
    worst = {"fused": 0.0, "unfused": 0.0}
    for (mn, k), times in sorted(shapes.items()):
        fused, chosen = times["fused"], selection[mn, k]
        gain = 100 * (1 - fused[chosen] / fused[default])
        losses = {b: loss(times[b], chosen) for b in worst}
        worst = {b: max(worst[b], losses[b]) for b in worst}
        print(f"{mn:6d} {k:6d}  {chosen:<18} {gain:14.1f}% {losses['fused']:11.1f}% "
              f"{losses['unfused']:7.1f}%  {min(fused, key=fused.get)}")
    return worst


def main():
    arguments = sys.argv[1:]
    checking = arguments[:1] == ["--check"]
    paths = arguments[checking:]
    if not paths or paths[0].startswith("-"):
        sys.exit(__doc__)
    shapes = read_times(paths)
    default = generator.VARIANTS[0].name
    if checking:
        with open(generator.TUNED_FILE, newline="") as f:
            tuned = [(int(r["mn"]), int(r["k"]), r["variant"])
                     for r in csv.DictReader(f)]
        if {t[:2] for t in tuned} & set(shapes):
            sys.exit("the check must not use shapes from the tuning run")
        selection = {(mn, k): select(tuned, mn, k) for mn, k in shapes}
    else:
        selection = {s: choose(t["fused"], t["unfused"], default)
                     for s, t in shapes.items()}
        with open(generator.TUNED_FILE, "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["mn", "k", "variant"])
            writer.writerows([mn, k, selection[mn, k]] for mn, k in sorted(shapes))
    worst = report(shapes, selection, default)
    print(f"largest loss: fused {worst['fused']:.1f}%, unfused {worst['unfused']:.1f}%")


if __name__ == "__main__":
    main()
