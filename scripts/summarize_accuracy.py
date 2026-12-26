#!/usr/bin/env python3
"""Find the smallest sufficient number of moduli from the output of bench_accuracy.

Usage: summarize_accuracy.py ACCURACY_SWEEP_CSV

A number of moduli is sufficient if its largest error, over all entries and random
seeds, is not larger than that of native DGEMM on the same matrices. The answer depends
on the measure (bench/error_measure.h), so there is one table for each, in Markdown.
"none" means that not even the largest number tested is sufficient. The other tables
show the errors themselves.
"""

import csv
import sys
from math import isnan

MEASURES = ("relative", "componentwise", "normwise")
TITLES = {"phi": "Entries (uniform - 0.5) * exp(phi * normal)",
          "graded": "Columns of A times 2^g, rows of B times 2^-g, g spread over"
                    " so many bits"}


def read(path):
    """{(input, spread, k): {num_moduli: {measure: largest error over all seeds}}}"""
    cases = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            case = cases.setdefault((r["input"], float(r["spread"]), int(r["k"])), {})
            worst = case.setdefault(int(r["num_moduli"]), dict.fromkeys(MEASURES, 0.0))
            for m in MEASURES:
                # Once NaN, always NaN; max() would depend on the order.
                error = float(r[m])
                if error > worst[m] or isnan(error):
                    worst[m] = error
    return cases


def smallest_sufficient(case, measure):
    """Smallest N such that N and all larger ones are at least as good as native.

    The comparison is written so that NaN counts as not sufficient.
    """
    best = None
    for n in sorted((n for n in case if n), reverse=True):
        if not case[n][measure] <= case[0][measure]:
            break
        best = n
    return best


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cases = read(sys.argv[1])
    depths = sorted({k for _, _, k in cases})
    for name, title in TITLES.items():
        spreads = sorted({s for i, s, _ in cases if i == name})
        print(f"## {title}\n")
        for measure in MEASURES:
            print(f"Smallest sufficient number of moduli, {measure} error:\n")
            table([name] + [f"k = {k}" for k in depths],
                  [[f"{s:g}"] + [str(smallest_sufficient(cases[name, s, k], measure)
                                     or "none") for k in depths] for s in spreads])
        k = depths[-1]
        counts = sorted(cases[name, spreads[0], k])  # 0, native, comes first
        for measure in MEASURES:
            print(f"Largest {measure} error, k = {k}:\n")
            table([name] + [f"N = {n}" if n else "native" for n in counts],
                  [[f"{s:g}"] + [f"{cases[name, s, k][n][measure]:.1e}" for n in counts]
                   for s in spreads])


if __name__ == "__main__":
    main()
