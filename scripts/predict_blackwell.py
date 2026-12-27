#!/usr/bin/env python3
"""Predict the emulated DGEMM on Blackwell GPUs from the model fitted on the A100.

Usage: predict_blackwell.py PARAMETERS_JSON [PUBLISHED_CSV]

PARAMETERS_JSON is written by perf_model.py. With PUBLISHED_CSV (docs/published_b200.csv),
the predictions for the B200 are compared with published measurements instead of listed.

Nothing was measured on Blackwell here. Each cost of the A100 model is scaled with the
hardware figure that limits it:

    fixed cost of a step      unchanged
    steps around the products, and the cost of output entries
                              memory bandwidth
    native DGEMM              FP64 peak
    INT8 multiply loop        between two rules, see below

The multiply loop does not reach the INT8 peak on the A100, and it is not known what the
lost time depends on. The two simplest assumptions are the limits of the prediction:

    same efficiency           all of the time scales with the INT8 peak
    limited by data supply    the time that the peak rate needs scales with the INT8 peak,
                              and the rest with the memory bandwidth

The central value is the mean of the two times. The range is made 10% wider on both sides,
the error that the model was allowed on the A100 itself. No predicted time is shorter than
the INT8 peak allows.

The steps around the products are not pure memory copies. But the FP32 rate, a measure of
the ordinary processors, grows by nearly the same factor as the bandwidth (3.8), so it
makes little difference which of the two limits them.
"""

import csv
import json
import sys

import perf_model

# Published figures for one GPU: dense INT8 and FP64 operations and bytes per second.
# Sources are listed in docs/PREDICTION_BLACKWELL.md.
A100 = {"int8": 624e12, "fp64": 19.5e12, "memory": 2.039e12}
GPUS = {
    "B200": {"int8": 4500e12, "fp64": 37e12, "memory": 7.7e12},
    # For the B300, NVIDIA gives 3 POPS with sparsity and 10 TFLOPS for eight GPUs. The 3
    # is rounded and can stand for 2.5 to 3.5, which is part of the uncertainty.
    "B300": {"int8": 187.5e12, "fp64": 1.25e12, "memory": 8e12,
             "int8_limits": (2.5 / 16 * 1e15, 3.5 / 16 * 1e15)},
}

MARGIN = 1.10  # factor by which the range is made wider on both sides


def scale(parameters, gpu, rule):
    """The parameters of the A100 model for another GPU.

    rule: "efficiency" or "supply", the two assumptions about the multiply loop.
    """
    int8, fp64, memory = (A100[x] / gpu[x] for x in ("int8", "fp64", "memory"))
    ideal = 2 / A100["int8"]  # seconds per multiply-add at the peak rate
    result = {}
    for name, value in parameters.items():
        if name.endswith("_start"):
            result[name] = value
        elif name.startswith("native"):
            result[name] = value * fp64
        elif name in ("product_multiply", "cublas_multiply"):
            # For cuBLAS at k = 256 this fitted value is below the time at the peak rate,
            # because part of the loop is in the cost of output entries. The remainder is
            # then negative, which is harmless: at the k used here, the slowdown term
            # makes the sum of both positive.
            rest = memory if rule == "supply" else int8
            result[name] = ideal * int8 + (value - ideal) * rest
        elif name == "cublas_slowdown":
            result[name] = value * (memory if rule == "supply" else int8)
        else:
            result[name] = value * memory
    return result


def predict(parameters, gpu, terms, int8_operations=0):
    """(shortest, central, longest) time in seconds.

    int8_operations: work of the products, which cannot run faster than the INT8 peak.
    """
    def times(int8):
        return [perf_model.seconds(scale(parameters, {**gpu, "int8": int8}, rule), terms)
                for rule in ("efficiency", "supply")]
    slowest, fastest = gpu.get("int8_limits", (gpu["int8"], gpu["int8"]))
    return (max(min(times(fastest)) / MARGIN, int8_operations / fastest),
            sum(times(gpu["int8"])) / 2,
            max(times(slowest)) * MARGIN)


def compare(parameters, path):
    """Print published rates on a B200 next to the predicted ones."""
    print("| Program | n | k | Moduli | Published | Predicted (range) | Error | In range "
          "| Missing time |\n|---|---|---|---|---|---|---|---|---|")
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            backend, n, k = r["backend"], int(r["n"]), int(r["k"])
            moduli, published = int(r["num_moduli"]), float(r["tflops"])
            terms = (perf_model.native(n, k) if backend == "native"
                     else perf_model.dgemm(backend, n, k, moduli))
            work = 2 * n * n * k
            times = predict(parameters, GPUS["B200"], terms, work * moduli)
            low, middle, high = (1e-12 * work / t for t in reversed(times))
            # A fixed cost that the model lacks would show as the same time everywhere.
            missing = 1e-12 * work / published - times[1]
            print(f"| {r['program']} | {n} | {k} | {moduli} | {published:g} "
                  f"| {middle:.0f} ({low:.0f} to {high:.0f}) "
                  f"| {middle / published - 1:+.0%} "
                  f"| {'yes' if low <= published <= high else 'no'} "
                  f"| {missing * 1e3:.2f} ms |")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        parameters = json.load(f)["parameters"]
    if len(sys.argv) == 3:
        compare(parameters, sys.argv[2])
        return

    def rates(gpu, backend, n, k, moduli=16):
        """Central rate and range in TFLOPS as text."""
        terms = (perf_model.native(n, k) if backend == "native"
                 else perf_model.dgemm(backend, n, k, moduli))
        operations = 0 if backend == "native" else 2 * n * n * k * moduli
        times = predict(parameters, gpu, terms, operations)
        low, middle, high = (2e-12 * n * n * k / t for t in reversed(times))
        digits = 0 if middle >= 20 else 1
        return f"{middle:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})"

    for name, gpu in GPUS.items():
        print(f"\n{name}: predicted TFLOPS, central (range); cublas backend\n")
        print("| n = k | 14 moduli | 15 moduli | 16 moduli | native |\n"
              "|---|---|---|---|---|")
        for n in (1024, 2048, 4096, 8192, 16384):
            print(f"| {n} | " + " | ".join(rates(gpu, "cublas", n, n, q)
                                           for q in (14, 15, 16))
                  + f" | {rates(gpu, 'native', n, n)} |")

    print("\nTime saved by a fused kernel over an unfused one, m = n = 8192\n")
    print("| k | A100 | " + " | ".join(GPUS) + " |\n|---|---|" + "---|" * len(GPUS))
    for k in (256, 1024, 4096, 8192, 16384):
        cells = []
        for gpu in (A100, *GPUS.values()):
            saved = []
            for rule in ("efficiency", "supply"):
                p = scale(parameters, gpu, rule)
                fused, unfused = (perf_model.seconds(p, perf_model.dgemm(b, 8192, k, 16))
                                  for b in ("fused", "unfused"))
                saved.append(1 - fused / unfused)
            low, high = (f"{100 * x:.0f}" for x in sorted(saved))
            cells.append(f"{low}%" if low == high else f"{low} to {high}%")
        print(f"| {k} | " + " | ".join(cells) + " |")

    # GEMMul8 also uses cuBLAS, but its other steps differ. The measured ratio of the two
    # programs on the A100 carries the prediction over to it.
    ratio = 0.377102934 / 0.36928406  # n = 16384, 16 moduli, job 30253709
    terms = perf_model.dgemm("cublas", 16384, 16384, 16)
    low, middle, high = (2e-12 * 16384**3 / t / ratio
                         for t in reversed(predict(parameters, GPUS["B200"], terms)))
    print(f"\nGEMMul8 on a B200, n = 16384, 16 moduli: {middle:.0f} TFLOPS "
          f"({low:.0f} to {high:.0f})")


if __name__ == "__main__":
    main()
