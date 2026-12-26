#!/usr/bin/env python3
"""Draw all figures of the documentation from the benchmark data in results/.

Usage: plot_all.py [OUTPUT_DIRECTORY]     default: docs/figures

    k_sweep.svg      rate of the three backends, and what fusion saves, against k
    throughput.svg   this library, GEMMul8 and fp64-emu against the matrix size
    accuracy.svg     error of the emulation against the spread of the exponents
    phases.svg       time of each step, without and with fusion

Needs matplotlib 3.6 or newer. RUNS names the job behind each figure; to use newer
measurements, change it. The same data and matplotlib version give the same files.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, no display needed
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

import summarize_accuracy  # noqa: E402  (in the same directory)

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"dgemm": "30253384", "compare": "30253709", "accuracy": "30253708"}
MODULI = 16  # of the emulated DGEMM, where a figure does not vary it

# Colours that readers with common forms of colour blindness can tell apart. A
# library or backend has the same colour in every figure. Native DGEMM is always the
# dashed grey line.
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
FUSED, UNFUSED, CUBLAS = "#257de0", "#f47230", "#00b894"
GEMMUL8, FP64_EMU = "#ec4647", "#008a17"
# One hue from light to dark, because the number of moduli is an ordered quantity.
MODULI_SHADES = {14: "#84b9f3", 16: "#519ced", 18: "#2370cd", 20: "#0f4a96"}
# Steps of the emulated DGEMM in the order in which they run.
PHASES = [("scale_s", "Scaling", "#257de0"),
          ("residues_s", "FP64 to INT8", "#f47230"),
          ("gemm_s", "INT8 products", "#00b894"),
          ("reduce_s", "INT32 to UINT8", "#f2a600"),
          ("crt_s", "Reconstruction", "#ee7fac")]


# ---- Data ------------------------------------------------------------------------


def path_of(run, name):
    return ROOT / "results" / RUNS[run] / name


def read(run, name):
    with open(path_of(run, name), newline="") as f:
        return list(csv.DictReader(f))


def series(rows, variant, num_moduli, x, value, keep):
    """Points (x, value) of one variant, sorted by x. `keep` selects the shapes."""
    points = [(int(r[x]), float(r[value])) for r in rows
              if r["variant"] == variant and int(r["num_moduli"]) == num_moduli
              and keep(r)]
    if not points:
        raise ValueError(f"no data for {variant} with {num_moduli} moduli")
    return sorted(points)


# ---- Style -----------------------------------------------------------------------


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "text.color": INK,
        # Text stays text, so it can be searched and is drawn with the reader's fonts.
        "svg.fonttype": "none",
        # Same names inside the file for the same data, so git shows real changes.
        "svg.hashsalt": "ozgemm",
        "lines.linewidth": 2, "lines.solid_capstyle": "round"})


def clean(ax, grid):
    """Light grid lines along one axis, no frame and no tick marks."""
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.tick_params(which="both", length=0, colors=MUTED)
    for side in ax.spines.values():
        side.set_visible(False)


def power_axis(ax, values, label):
    """Logarithmic axis that shows exactly the measured values."""
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(v) for v in values])
    ax.set_xlabel(label, color=MUTED)


def line(ax, points, colour, name):
    """A line with a dot at each measured point."""
    ax.plot(*zip(*points), color=colour, marker="o", markersize=6.5,
            markeredgecolor="white", markeredgewidth=1.2, label=name)


def native_line(ax, points):
    ax.plot(*zip(*points), color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)),
            label="Native DGEMM", zorder=1.5)


def heading(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK, pad=8)


def finish(fig, title, output):
    fig.suptitle(title, x=0.015, y=0.98, ha="left", fontsize=12, fontweight="bold")
    # No creation date, for the same reason as the hash salt.
    fig.savefig(output, metadata={"Date": None})
    plt.close(fig)
    print(output)


def legend(fig, handles, labels, y):
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.007, y),
               ncols=len(labels), frameon=False, fontsize=9, handlelength=1.6,
               columnspacing=1.6)


# ---- Figures ---------------------------------------------------------------------


def plot_k_sweep(output):
    rows = read("dgemm", "dgemm.csv")
    mn = 8192

    def points(variant, num_moduli, value):
        return series(rows, variant, num_moduli, "k", value,
                      lambda r: int(r["n"]) == mn)

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), width_ratios=(1.35, 1))
    for variant, name, colour in (("oz2-fused", "Fused", FUSED),
                                  ("oz2-unfused", "Unfused", UNFUSED),
                                  ("oz2-cublas", "cuBLAS", CUBLAS)):
        line(left, points(variant, MODULI, "rate"), colour, name)
    native = points("native", 0, "rate")
    native_line(left, native)
    depths = [k for k, _ in native]
    left.set_ylim(0, 35)
    heading(left, "Rate of the whole DGEMM in TFLOPS")

    fused = points("oz2-fused", MODULI, "median_s")
    unfused = points("oz2-unfused", MODULI, "median_s")
    saved = [(k, 100 * (1 - t / u)) for (k, t), (_, u) in zip(fused, unfused)]
    line(right, saved, FUSED, None)
    for k, s in saved:
        right.annotate(f"{s:.0f}%", (k, s), (6, 6), textcoords="offset points",
                       color=INK, fontsize=9)
    right.set_ylim(0, 60)
    right.set_yticks(range(0, 61, 20), [f"{y}%" for y in range(0, 61, 20)])
    heading(right, "Time saved by fusion alone")
    for ax in (left, right):
        power_axis(ax, depths, "Inner dimension k")
        ax.set_xlim(depths[0] / 1.25, depths[-1] * 1.6)
        ax.tick_params(axis="x", labelsize=8.5)
        clean(ax, "y")
    legend(fig, *left.get_legend_handles_labels(), 0.93)
    fig.subplots_adjust(left=0.045, right=0.985, top=0.76, bottom=0.13, wspace=0.16)
    finish(fig, f"Fusion pays off from k = {depths[0]} to {depths[-1]}, most of all for"
           f" small k (m = n = {mn}, {MODULI} moduli)", output)


def plot_throughput(output):
    rows = read("compare", "compare.csv")

    def points(variant, num_moduli):
        return series(rows, variant, num_moduli, "n", "rate",
                      lambda r: r["n"] == r["k"])

    fig, ax = plt.subplots(figsize=(8, 3.9))
    for variant, name, colour in (("ozgemm/fused", "This library, fused", FUSED),
                                  ("gemmul8/fast", "GEMMul8", GEMMUL8),
                                  ("fp64emu/auto-transposed", "fp64-emu", FP64_EMU)):
        data = points(variant, MODULI)
        line(ax, data, colour, name)
        # The two lower lines end close together, so their labels move apart.
        shift = {GEMMUL8: 5, FP64_EMU: -5}.get(colour, 0)
        ax.annotate(f"{data[-1][1]:.1f}", data[-1], (9, shift), va="center",
                    textcoords="offset points", color=INK, fontsize=9)
    native = points("ozgemm/native", 0)
    native_line(ax, native)
    ax.annotate(f"{native[-1][1]:.1f}", native[-1], (9, 0), va="center",
                textcoords="offset points", color=INK, fontsize=9)
    sizes = [n for n, _ in native]
    power_axis(ax, sizes, "Matrix size, m = n = k")
    ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.3)
    ax.set_ylim(0, 35)
    heading(ax, "TFLOPS")
    clean(ax, "y")
    legend(fig, *ax.get_legend_handles_labels(), 0.93)
    fig.subplots_adjust(left=0.05, right=0.985, top=0.76, bottom=0.13)
    finish(fig, f"Ozaki-II libraries on the same A100, {MODULI} moduli", output)


def plot_accuracy(output):
    depth = 16384
    cases = summarize_accuracy.read(path_of("accuracy", "accuracy_sweep.csv"))
    # Largest error over all random seeds; 0 moduli stand for native DGEMM.
    worst = {(name, spread, n): errors["componentwise"]
             for (name, spread, k), case in cases.items() if k == depth
             for n, errors in case.items()}

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1), sharey=True)
    for ax, name, label, title in (
            (axes[0], "phi", "Spread phi of the exponents",
             "Entries (uniform - 0.5) exp(phi normal)"),
            (axes[1], "graded", "Spread of the column sizes of A in bits",
             "Columns of A scaled, rows of B scaled back")):
        spreads = sorted({s for i, s, _ in worst if i == name})
        native_line(ax, [(s, worst[name, s, 0]) for s in spreads])
        for n, colour in MODULI_SHADES.items():
            line(ax, [(s, worst[name, s, n]) for s in spreads], colour,
                 f"{n} moduli")
        ax.set_yscale("log")
        ax.set_ylim(1e-18, 1e-3)
        ax.yaxis.set_major_locator(FixedLocator([10.0**e for e in range(-18, -2, 3)]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(spreads if name == "graded" else range(5))
        ax.set_xlabel(label, color=MUTED)
        heading(ax, title)
        clean(ax, "y")
    legend(fig, *axes[0].get_legend_handles_labels(), 0.93)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.76, bottom=0.13, wspace=0.08)
    finish(fig, f"Largest error relative to |A| |B|, k = {depth}: widely spread"
           " exponents need more moduli", output)


def plot_phases(output):
    """Two bars per size: unfused and fused.

    The length of a bar is the total time measured without profiling. The steps
    divide it in proportion to their profiled times, because profiling adds a few
    microseconds, which is visible for small matrices.
    """
    native = {r["n"]: float(r["median_s"]) for r in read("dgemm", "dgemm.csv")
              if r["variant"] == "native" and r["k"] == r["n"]}
    rows = {(r["backend"], r["n"]): r for r in read("dgemm", "phases.csv")
            if int(r["num_moduli"]) == MODULI and r["k"] == r["n"]}

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ticks = []
    for group, n in enumerate(sorted(native, key=int)):
        for i, backend in enumerate(("unfused", "fused")):
            r = rows[backend, n]
            y = group + 0.38 * i
            ticks.append((y, f"n = {n}, {backend}" if i == 0 else backend))
            total = float(r["unprofiled_total_s"]) / native[n]
            profiled = sum(float(r[column]) for column, _, _ in PHASES)
            left = 0.0
            for column, label, colour in PHASES:
                width = total * float(r[column]) / profiled
                # The white edge leaves a gap between neighbouring segments.
                ax.barh(y, width, left=left, height=0.3, color=colour,
                        edgecolor="white", linewidth=1.2,
                        label=label if not ticks[1:] else None)
                left += width
            # Keep the label clear of the line that marks native DGEMM.
            x = 1.0 if 0.88 < left <= 1.0 else left
            ax.text(x + 0.02, y, f"{total:.2f}", va="center", color=INK, fontsize=9)
    ax.axvline(1.0, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=3)
    ax.text(1.02, -0.42, "native DGEMM = 1", color=MUTED, va="center", fontsize=9)
    ax.set_yticks(*zip(*ticks))
    ax.set_xlim(left=0)
    ax.set_ylim(len(native) - 0.35, -0.6)  # smallest size at the top
    ax.set_xlabel("GPU time relative to native DGEMM (lower is better)", color=MUTED)
    clean(ax, "x")
    legend(fig, *ax.get_legend_handles_labels(), 0.94)
    fig.subplots_adjust(left=0.18, right=0.97, top=0.86, bottom=0.11)
    finish(fig, f"Where the time goes, without and with fusion ({MODULI} moduli)",
           output)


def main():
    if len(sys.argv) > 2 or sys.argv[1:2] in (["-h"], ["--help"]):
        sys.exit(__doc__)
    folder = Path(sys.argv[1]) if len(sys.argv) == 2 else ROOT / "docs" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    set_style()
    plot_k_sweep(folder / "k_sweep.svg")
    plot_throughput(folder / "throughput.svg")
    plot_accuracy(folder / "accuracy.svg")
    plot_phases(folder / "phases.svg")


if __name__ == "__main__":
    main()
