#!/usr/bin/env python3
"""Table of memory traffic and Tensor Core use per kernel, from scripts/profile.sh.

Usage: summarize_profile.py NCU_CSV M N K [M N K ...]

The shapes must be given in the order in which bench_fusion ran them. Traffic is
divided by the number of output elements, m * n.
"""

import csv
import sys
from collections import defaultdict


def kernel_kind(name):
    """Which part of bench_fusion a kernel belongs to, or None for the setup."""
    if "ReduceProduct" in name:  # output operator of the fused kernel
        return "fused"
    if "ozgemm" not in name and "LinearCombinationClamp<int, 4, int, int" in name:
        return "unfused-gemm"
    if "reduce_kernel" in name:
        return "reduce"
    if "fill_kernel" in name:
        return None
    return "cublas-gemm"


def read_metrics(path):
    """One dictionary per kernel launch, in order: kind and metric values."""
    with open(path, newline="") as f:
        # Messages of the profiler (==PROF== ...) surround the table.
        lines = [line for line in f if line.startswith('"')]
    launches = defaultdict(dict)
    for row in csv.DictReader(lines):
        if not row["ID"]:
            continue  # row with the units
        launch = launches[int(row["ID"])]
        launch["kind"] = kernel_kind(row["Kernel Name"])
        if "Metric Name" in row:  # one row per metric
            launch[row["Metric Name"]] = float(row["Metric Value"].replace(",", ""))
        else:                     # one column per metric
            for key, value in row.items():
                if "__" in key:
                    launch[key] = float(value.replace(",", ""))
    return [launches[i] for i in sorted(launches) if launches[i]["kind"]]


def main():
    sizes = [int(x) for x in sys.argv[2:]]
    if len(sys.argv) < 5 or len(sizes) % 3:
        sys.exit(__doc__)
    shapes = [sizes[i:i + 3] for i in range(0, len(sizes), 3)]
    launches = read_metrics(sys.argv[1])
    order = ["cublas-gemm", "unfused-gemm", "reduce", "fused"]
    if [x["kind"] for x in launches] != order * len(shapes):
        sys.exit(f"unexpected kernels: {[x['kind'] for x in launches]}")

    l2 = "lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_"
    print("Bytes per output element; Tensor Core busy in % of active cycles\n")
    print("| m = n | k | Kernel | DRAM read | DRAM written | L2 read | L2 written "
          "| INT8 instructions / minimum | Tensor Core busy | Spill instructions |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for i, x in enumerate(launches):
        m, n, k = shapes[i // len(order)]
        per_element = [x[key] / (m * n) for key in (
            "dram__bytes_read.sum", "dram__bytes_write.sum", l2 + "ld.sum",
            l2 + "st.sum")]
        # One mma.sync of a warp multiplies 16 x 32 by 32 x 8 entries.
        needed = m * n * k / (16 * 8 * 32)
        spills = (x["smsp__inst_executed_op_local_ld.sum"]
                  + x["smsp__inst_executed_op_local_st.sum"])
        # An SM has 4 Tensor Cores, and the counter adds up their busy cycles.
        busy = (100 * x["sm__pipe_tensor_op_imma_cycles_active.sum"]
                / (4 * x["sm__cycles_active.sum"]))
        print(f"| {m} | {k} | {x['kind']} | "
              + " | ".join(f"{v:.2f}" for v in per_element)
              + f" | {x['sm__inst_executed_pipe_tensor_op_imma.sum'] / needed:.3f}"
              + f" | {busy:.0f}% | {spills:.0f} |")


if __name__ == "__main__":
    main()
