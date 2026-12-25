#!/usr/bin/env bash
# Run the full test suite on one A100 of any type.
#
# Usage, from the project root on Levante:
#   source env/local.sh && sbatch --wait slurm/test.sbatch
# The job fails if any test fails.
#
#SBATCH --job-name=oz-test
# Slurm uses whichever partition can start the job first. gpu-devel is meant
# for testing but has few nodes.
#SBATCH --partition=gpu-devel,gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --time=00:10:00
#SBATCH --output=slurm-%x-%j.out
set -eo pipefail   # no "-u": the module system reads unset variables
source "$SLURM_SUBMIT_DIR/slurm/common.sh"

require_current_build
print_provenance
ctest --test-dir build --output-on-failure
