#!/usr/bin/env bash
# Run a program under Nsight Compute and record memory traffic, Tensor Core use and
# register spills of every kernel it starts.
#
# Usage, from the project root on Levante:
#   sbatch slurm/bench.sbatch scripts/profile.sh ./build/bench_fusion \
#          --once yes --k-values 1024,8192
# Writes ncu.csv to the result directory. scripts/summarize_profile.py reads it.
#
# Times under the profiler are not benchmark results: it repeats every kernel
# several times, fixes the clock speed and empties the caches in between.
set -euo pipefail

metrics=(
  # Bytes moved between GPU memory and the L2 cache.
  dram__bytes_read.sum
  dram__bytes_write.sum
  # Bytes requested from the L2 cache by loads and stores. Up to 40 MB of written
  # data can stay in L2 when a kernel ends, so DRAM alone undercounts writes.
  lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_ld.sum
  lts__t_bytes_equiv_l1sectormiss_pipe_lsu_mem_global_op_st.sum
  # INT8 Tensor Core instructions, and cycles in which the unit was busy.
  sm__inst_executed_pipe_tensor_op_imma.sum
  sm__pipe_tensor_op_imma_cycles_active.sum
  sm__cycles_active.sum
  # Loads and stores of registers that were spilled to memory.
  smsp__inst_executed_op_local_ld.sum
  smsp__inst_executed_op_local_st.sum
)
# --print-units base: plain bytes instead of a unit that changes from row to row.
ncu --csv --print-units base --log-file "$OZGEMM_RESULT_DIR/ncu.csv" \
    --metrics "$(IFS=,; echo "${metrics[*]}")" "$@"
# Keep only the table. The status lines around it contain the path of the program,
# which does not belong in published results.
sed -i '/^==/d' "$OZGEMM_RESULT_DIR/ncu.csv"
