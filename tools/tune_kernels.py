#!/usr/bin/env python3
"""Select the fastest kernel variant for each shape measured by bench_variants.

Usage: tune_kernels.py VARIANTS_CSV...            write tools/tuned_kernels.csv
       tune_kernels.py --check VARIANTS_CSV...    judge the stored selection

Several files are taken together; no shape may occur in more than one.

The choice is made from the times of the fused kernels and used for the unfused ones
too, so that the two backends still differ in fusion alone. The script reports how much
the unfused backend loses by that.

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

# Another variant must be faster than the first one by more than this. Smaller
# differences are of the size that separates two runs or two GPUs.
MIN_GAIN = 0.01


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


def choose(times, default):
    """The fastest variant, or the default if that is nearly as fast."""
    best = min(times, key=times.get)
    return best if times[best] < (1 - MIN_GAIN) * times[default] else default


def select(tuned, mn, k):
    """The same rule as select_kernel_variant in ozgemm/kernel_variants.h."""
    return min(tuned, key=lambda t: hypot(log2(mn / t[0]), log2(k / t[1])))[2]


def loss(times, chosen):
    """How much longer the chosen variant takes than the fastest, in percent."""
    return 100 * (times[chosen] / min(times.values()) - 1)


def report(shapes, selection, default):
    """Print one line per shape. Returns the largest loss of the fused kernels."""
    print(f"{'mn':>6} {'k':>6}  {'selected':<18} {'gain over first':>15} "
          f"{'loss: fused':>12} {'unfused':>8}  fastest")
    worst = 0.0
    for (mn, k), times in sorted(shapes.items()):
        fused, chosen = times["fused"], selection[mn, k]
        gain = 100 * (1 - fused[chosen] / fused[default])
        worst = max(worst, loss(fused, chosen))
        print(f"{mn:6d} {k:6d}  {chosen:<18} {gain:14.1f}% {loss(fused, chosen):11.1f}% "
              f"{loss(times['unfused'], chosen):7.1f}%  {min(fused, key=fused.get)}")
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
        selection = {s: choose(t["fused"], default) for s, t in shapes.items()}
        with open(generator.TUNED_FILE, "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["mn", "k", "variant"])
            writer.writerows([mn, k, selection[mn, k]] for mn, k in sorted(shapes))
    worst = report(shapes, selection, default)
    print(f"largest loss of the fused backend: {worst:.1f}%")


if __name__ == "__main__":
    main()
