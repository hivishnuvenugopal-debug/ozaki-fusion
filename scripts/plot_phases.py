#!/usr/bin/env python3
"""Plot where the emulated DGEMM spends its time, relative to native DGEMM.

Usage: plot_phases.py RESULT_DIRECTORY OUTPUT.svg [NUM_MODULI]

RESULT_DIRECTORY holds dgemm.csv and phases.csv, written by bench_dgemm.

The length of a bar is the total time measured without profiling. The phases
divide it in proportion to their profiled times, because profiling adds about
3 microseconds per event, which is visible for small matrices.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no display needed
import matplotlib.pyplot as plt  # noqa: E402

# Phases in the order in which they run. The colours are told apart by readers
# with common forms of colour blindness when used in this order.
PHASES = [("scale_s", "Scaling", "#257de0"),
          ("residues_s", "FP64 to INT8", "#f47230"),
          ("gemm_s", "INT8 products", "#00b894"),
          ("reduce_s", "INT32 to UINT8", "#f2a600"),
          ("crt_s", "Reconstruction", "#ee7fac")]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    results, output = Path(sys.argv[1]), sys.argv[2]
    num_moduli = sys.argv[3] if len(sys.argv) == 4 else "16"
    native = {r["n"]: float(r["median_s"]) for r in read(results / "dgemm.csv")
              if r["variant"] == "native" and r["k"] == r["n"]}
    rows = [r for r in read(results / "phases.csv")
            if r["num_moduli"] == num_moduli
            # Older files hold only square products with the cuBLAS backend.
            and r.get("backend", "cublas") == "cublas" and r.get("k", r["n"]) == r["n"]]

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10,
                         "svg.fonttype": "none", "text.color": INK,
                         # Same bytes for the same data, so git shows real changes.
                         "svg.hashsalt": "ozgemm"})
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for y, r in enumerate(rows):
        total = float(r["unprofiled_total_s"]) / native[r["n"]]
        profiled = sum(float(r[column]) for column, _, _ in PHASES)
        left = 0.0
        for column, label, colour in PHASES:
            width = total * float(r[column]) / profiled
            # The white edge leaves a gap between neighbouring segments.
            ax.barh(y, width, left=left, height=0.5, color=colour,
                    edgecolor="white", linewidth=1.2,
                    label=label if y == 0 else None)
            left += width
        # Keep the label clear of the line that marks native DGEMM.
        x = 1.0 if 0.7 < left <= 1.0 else left
        ax.text(x + 0.04, y, f"{total:.2f}", va="center", color=INK)
    ax.axvline(1.0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=3)
    ax.text(1.03, -0.62, "native DGEMM = 1", color=MUTED, va="center", fontsize=9)

    ax.set_yticks(range(len(rows)), [f"n = {r['n']}" for r in rows])
    ax.set_xlim(left=0)
    ax.set_ylim(len(rows) - 0.5, -0.85)  # smallest size at the top
    ax.set_xlabel("GPU time relative to native DGEMM (lower is better)", color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, colors=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.suptitle(f"Emulated DGEMM on A100, {num_moduli} moduli, cuBLAS backend",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.93), ncols=len(PHASES),
               frameon=False, fontsize=9, handlelength=0.9, columnspacing=1.4)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.82, bottom=0.14)
    # No creation date, for the same reason as the hash salt.
    metadata = {"Date": None} if output.endswith(".svg") else None
    fig.savefig(output, dpi=150, metadata=metadata)


if __name__ == "__main__":
    main()
