#!/usr/bin/env bash
# Run one benchmark command on an 80 GB A100 and keep its output.
#
# Usage, from the project root on Levante:
#   source env/local.sh && sbatch slurm/bench.sbatch ./build/<program> [args]
#
# Output goes to results/<job id>/:
#   provenance.txt   commit, tool versions, GPU state before and after
#   output.txt       everything the program printed
# The program also gets this directory as OZGEMM_RESULT_DIR, for CSV files.
#
#SBATCH --job-name=oz-bench
#SBATCH --partition=gpu
#SBATCH --nodes=1
# Always the same GPU type. The 40 GB model has slower memory, and memory speed
# is exactly what this study depends on.
#SBATCH --gpus=a100_80:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
set -eo pipefail   # no "-u": the module system reads unset variables
source "$SLURM_SUBMIT_DIR/slurm/common.sh"

if [ "$#" -eq 0 ]; then
  echo "usage: sbatch slurm/bench.sbatch <command> [args]" >&2
  exit 1
fi

require_current_build
export OZGEMM_RESULT_DIR="$PWD/results/$SLURM_JOB_ID"
mkdir -p "$OZGEMM_RESULT_DIR"

{
  echo "command         $*"
  print_provenance
} | tee "$OZGEMM_RESULT_DIR/provenance.txt"

# Record the final GPU state even if the benchmark fails, then pass its exit
# code on so that Slurm marks the job as failed.
status=0
"$@" 2>&1 | tee "$OZGEMM_RESULT_DIR/output.txt" || status=$?
{
  echo "exit status     $status"
  print_gpu_state
} | tee -a "$OZGEMM_RESULT_DIR/provenance.txt"
exit "$status"
