#!/usr/bin/env python3
"""Performance model of the emulated DGEMM, fitted to measured times.

Usage: perf_model.py fit PARAMETERS_JSON --products VARIANTS_CSV... --steps JOB_DIR
       perf_model.py show PARAMETERS_JSON

VARIANTS_CSV is written by bench_variants: products of all moduli, fused and unfused.
JOB_DIR is a job of bench_dgemm with dgemm.csv and phases.csv: native DGEMM and the
time of each step.

The time of a DGEMM is the sum of its steps, as they run one after the other:

    scaling + residues + products [+ separate reduction] + reconstruction

A step has a fixed cost (starting kernels, waiting for them) and a cost for each unit of
work. N is the number of moduli:

    scaling         start + c (m + n) k            reads A and B
    residues        start + c (m + n) k (8 + N)    bytes: 8 read, N written per entry
    reduction       c m n N                        INT32 read, UINT8 written
    reconstruction  start + c m n (N + 8)          bytes: N read, 8 written per entry
    native DGEMM    start + m n (c0 + c1 k)

The reduction has no fixed cost, because the measurements do not determine one: it came
out negative when some of them were left out.

The CUTLASS products, all moduli in one launch, are computed in blocks, one for each
tile of the output:

    fused           start + E (c0 + c1 k)
    unfused         start + E (c0 + c1 k + c2)

c1 is the multiply loop, which is the same code in both. c0 is the cost of an output
entry besides that loop, and c2 what writing INT32 instead of UINT8 adds to it. E is
the number of output entries, rounded up to full rounds: if 256 blocks run on 108
processors (SMs), the third round is only partly filled but takes as long as the others.

The products of cuBLAS get slower per operation as k grows. The reason is not known,
so the last term only describes the measurement:

    cublas          start + m n N (c0 + k (c1 + c2 log2(k / 256)))

All times are linear in the parameters. The fit minimises the squares of the relative
errors, because the times span four orders of magnitude and small ones matter as much
as large ones.

Not in the model: m != n, inputs that need a second scaling pass, and k above 16384,
where all backends get slower for an unknown reason.
"""

import argparse
import csv
import json
import sys
from math import ceil, log, log2
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import tune_kernels  # noqa: E402  (needs the path set above)

SMS = 108  # processors of an A100
BACKENDS = ("cublas", "unfused", "fused")

with open(ROOT / "tools" / "tuned_kernels.csv", newline="") as _f:
    TUNED = [(int(r["mn"]), int(r["k"]), r["variant"]) for r in csv.DictReader(_f)]


def selected_variant(n, k):
    """Name of the kernel variant that the library uses for this shape."""
    return tune_kernels.select(TUNED, n, k)


def rounded_entries(n, k, moduli, sms=SMS):
    """Output entries of all products, rounded up to full rounds of blocks."""
    tile_m, tile_n = (int(x) for x in selected_variant(n, k).split("x")[:2])
    blocks = moduli * ceil(n / tile_m) * ceil(n / tile_n)
    return ceil(blocks / sms) * sms * tile_m * tile_n


# The terms of each step: {parameter: amount of work}. The time of a step is the sum of
# parameter * amount. m = n in all of them.

def scaling(n, k, moduli):
    return {"scaling_start": 1, "scaling_entry": 2 * n * k}


def residues(n, k, moduli):
    return {"residues_start": 1, "residues_byte": 2 * n * k * (8 + moduli)}


def reduction(n, k, moduli):
    return {"reduction_entry": n * n * moduli}


def reconstruction(n, k, moduli):
    return {"crt_start": 1, "crt_byte": n * n * (moduli + 8)}


def native(n, k):
    return {"native_start": 1, "native_entry": n * n, "native_multiply": n * n * k}


def products(backend, n, k, moduli):
    """The INT8 products, for the fused backend with the reduction inside."""
    if backend == "cublas":
        entries = n * n * moduli
        return {"cublas_start": 1, "cublas_entry": entries,
                "cublas_multiply": entries * k,
                "cublas_slowdown": entries * k * log2(k / 256)}
    entries = rounded_entries(n, k, moduli)
    terms = {"product_start": 1, "product_entry": entries,
             "product_multiply": entries * k}
    if backend == "unfused":
        terms["product_int32"] = entries
    return terms


def reduced_products(backend, n, k, moduli):
    """From the residues of A and B to the residues of the product."""
    terms = products(backend, n, k, moduli)
    if backend != "fused":
        terms.update(reduction(n, k, moduli))
    return terms


def dgemm(backend, n, k, moduli):
    """The whole emulated DGEMM."""
    return {**scaling(n, k, moduli), **residues(n, k, moduli),
            **reduced_products(backend, n, k, moduli), **reconstruction(n, k, moduli)}


def seconds(parameters, terms):
    return sum(parameters[name] * amount for name, amount in terms.items())


def fit(samples):
    """Parameters that minimise the squared relative errors.

    samples: list of (terms, measured seconds). Terms may differ between samples, which
    is how backends share parameters.
    """
    names = list(dict.fromkeys(name for terms, _ in samples for name in terms))
    # Dividing each equation by its measured time makes all errors relative ones.
    matrix = np.array([[terms.get(name, 0) / t for name in names]
                       for terms, t in samples])
    # The amounts differ by more than 10 orders of magnitude. Scale the columns to
    # length 1, or rounding errors would hide the small ones.
    length = np.linalg.norm(matrix, axis=0)
    solution, _, rank, _ = np.linalg.lstsq(matrix / length, np.ones(len(samples)),
                                           rcond=None)
    if rank < len(names):
        raise ValueError(f"the samples do not determine all of {names}")
    parameters = dict(zip(names, (solution / length).tolist()))
    # A negative cost has no meaning and would make predictions outside the data absurd.
    negative = [name for name, value in parameters.items() if value < 0]
    if negative:
        raise ValueError(f"negative cost: {negative}")
    return parameters


def read_products(paths):
    """Samples {(backend, n, k): (terms, seconds)} for the variants the library uses."""
    samples = {}
    for path in paths:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                backend, variant = r["variant"].split(":")
                n, k, moduli = int(r["n"]), int(r["k"]), int(r["num_moduli"])
                if variant == selected_variant(n, k):
                    samples[backend, n, k] = (reduced_products(backend, n, k, moduli),
                                              float(r["median_s"]))
    return samples


def read_steps(job):
    """Samples of each step, {step: {(backend, n, k): (terms, seconds)}}.

    Only the three plain backends are read, not those with a fixed variant ("@").
    """
    steps = {"scaling": {}, "residues": {}, "reduction": {}, "reconstruction": {},
             "cublas": {}, "native": {}}
    with open(Path(job) / "phases.csv", newline="") as f:
        for r in csv.DictReader(f):
            backend = r["backend"]
            if backend not in BACKENDS:
                continue
            n, k, moduli = int(r["n"]), int(r["k"]), int(r["num_moduli"])
            key, shape = (backend, n, k), (n, k, moduli)
            steps["scaling"][key] = (scaling(*shape), float(r["scale_s"]))
            steps["residues"][key] = (residues(*shape), float(r["residues_s"]))
            steps["reconstruction"][key] = (reconstruction(*shape), float(r["crt_s"]))
            if backend != "fused":
                steps["reduction"][key] = (reduction(*shape), float(r["reduce_s"]))
            if backend == "cublas":
                steps["cublas"][key] = (products(backend, *shape), float(r["gemm_s"]))
    with open(Path(job) / "dgemm.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["variant"] == "native":
                n, k = int(r["n"]), int(r["k"])
                steps["native"]["native", n, k] = native(n, k), float(r["median_s"])
    return steps


def left_out_errors(samples):
    """Relative error of each shape when the fit has not seen it.

    All samples of a shape are left out together: its backends are measured in the
    same run and would give each other away.
    """
    errors = {}
    for shape in dict.fromkeys(key[1:] for key in samples):
        parameters = fit([s for key, s in samples.items() if key[1:] != shape])
        for key, (terms, measured) in samples.items():
            if key[1:] == shape:
                errors[key] = seconds(parameters, terms) / measured - 1
    return errors


def read_totals(job):
    """{(backend, n, k): (terms, seconds)} of whole emulated DGEMMs."""
    samples = {}
    with open(Path(job) / "dgemm.csv", newline="") as f:
        for r in csv.DictReader(f):
            backend = r["variant"].replace("oz2-", "")
            if backend in BACKENDS:
                n, k, moduli = int(r["n"]), int(r["k"]), int(r["num_moduli"])
                samples[backend, n, k] = (dgemm(backend, n, k, moduli),
                                          float(r["median_s"]))
    return samples


def errors_of(parameters, samples):
    """Relative error of each prediction; positive if it is too slow."""
    return {key: seconds(parameters, terms) / measured - 1
            for key, (terms, measured) in samples.items()}


def describe(errors):
    size = sorted(abs(e) for e in errors.values())
    key = max(errors, key=lambda x: abs(errors[x]))
    return (f"mean {sum(size) / len(size):5.1%}, largest {errors[key]:+6.1%} at "
            f"{key[0]} n={key[1]} k={key[2]}, {sum(e <= 0.1 for e in size)} of "
            f"{len(size)} within 10%")


def run_fit(arguments):
    groups = read_steps(arguments.steps)
    # The separate reduction is in the time of the unfused products as well as in the
    # step times. Fitting both together uses all that is known about it.
    groups["products"] = read_products(arguments.products)
    for (backend, n, k), sample in groups.pop("reduction").items():
        groups["products"]["reduction by " + backend, n, k] = sample
    parameters = {}
    for name, samples in groups.items():
        parameters.update(fit(list(samples.values())))
        errors = errors_of(parameters, samples)
        print(f"{name}\n  fitted:           {describe(errors)}")
        print(f"  shape left out:   {describe(left_out_errors(samples))}")
        if arguments.verbose:
            for key, (terms, measured) in samples.items():
                print(f"    {key[0]:<22} n={key[1]:<6} k={key[2]:<6} "
                      f"{measured * 1e3:9.4f} ms {errors[key]:+6.1%}")
    # The whole DGEMM was timed without the events between the steps, and nothing was
    # fitted to it. This tests whether its time really is the sum of the steps.
    totals = errors_of(parameters, read_totals(arguments.steps))
    print(f"whole DGEMM\n  sum of the steps: {describe(totals)}")
    if arguments.verbose:
        for key, error in totals.items():
            print(f"    {key[0]:<22} n={key[1]:<6} k={key[2]:<6} {error:+6.1%}")
    # Keep the job numbers with the parameters, so that no later check uses the same data.
    jobs = [Path(p).resolve().parent.name for p in arguments.products]
    jobs.append(Path(arguments.steps).resolve().name)
    with open(arguments.parameters, "w") as f:
        json.dump({"fitted_to_jobs": jobs, "parameters": parameters}, f, indent=2)
        f.write("\n")
    print()
    show(parameters)


def show(parameters):
    """Print the parameters in units that can be compared with the hardware."""
    p = parameters
    print("Fixed cost in microseconds")
    for name, value in p.items():
        if name.endswith("_start"):
            print(f"  {name[:-6]:<16}{value * 1e6:8.1f}")
    print("Rate of the multiply loops, without the cost of output entries")
    print(f"  CUTLASS         {2e-12 / p['product_multiply']:8.0f} TOPS")
    # For cuBLAS, the rate at which the time grows with k (the derivative). Dividing the
    # work by the time of the terms with k would give more than the hardware can do.
    for k in (256, 16384):
        growth = (p["cublas_multiply"]
                  + p["cublas_slowdown"] * (log2(k / 256) + 1 / log(2)))
        print(f"  cuBLAS, k = {k:<6}{2e-12 / growth:6.0f} TOPS")
    print(f"  native          {2e-12 / p['native_multiply']:8.1f} TFLOPS")
    print("Memory traffic of the steps in TB/s")
    print(f"  scaling         {8e-12 / p['scaling_entry']:8.2f}")
    print(f"  residues        {1e-12 / p['residues_byte']:8.2f}")
    print(f"  reduction       {5e-12 / p['reduction_entry']:8.2f}")
    print(f"  reconstruction  {1e-12 / p['crt_byte']:8.2f}")
    print("Picoseconds for each output entry and modulus, whatever k is")
    print(f"  in the fused kernel              {p['product_entry'] * 1e12:6.2f}")
    print(f"  more in the unfused kernel       {p['product_int32'] * 1e12:6.2f}")
    print(f"  separate reduction               {p['reduction_entry'] * 1e12:6.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    f = commands.add_parser("fit", help="fit the parameters and store them")
    f.add_argument("parameters")
    f.add_argument("--products", nargs="+", required=True)
    f.add_argument("--steps", required=True)
    f.add_argument("--verbose", action="store_true", help="show every sample")
    s = commands.add_parser("show", help="print stored parameters")
    s.add_argument("parameters")
    arguments = parser.parse_args()
    if arguments.command == "fit":
        run_fit(arguments)
    else:
        with open(arguments.parameters) as file:
            show(json.load(file)["parameters"])


if __name__ == "__main__":
    main()
