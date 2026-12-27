# Shared by the job scripts: environment and provenance. Sourced, not run.

# Slurm runs a copy of the job script from its own spool directory, so paths
# relative to the script do not work. Jobs must be submitted from the project
# root, which Slurm records here.
cd "$SLURM_SUBMIT_DIR"
if [ ! -f env/levante.sh ]; then
  echo "submit this job from the project root" >&2
  exit 1
fi
source env/levante.sh

# Stop if the programs were not built from the source tree that is present.
# build/BUILD_VERSION is written by scripts/build.sh, and SOURCE_VERSION by
# scripts/sync.sh. In a git clone the version is determined below instead, so that
# changes since the build are noticed. Without this check, results could be
# attributed to the wrong commit.
require_current_build() {
  if ! cmp -s SOURCE_VERSION build/BUILD_VERSION; then
    echo "build is missing or older than the source; run scripts/build.sh" >&2
    exit 1
  fi
}

if [ -e .git ]; then scripts/source_version.sh > SOURCE_VERSION; fi

# Benchmarks write this into every CSV row.
if [ -f SOURCE_VERSION ]; then
  OZGEMM_SOURCE="$(cat SOURCE_VERSION)"
  export OZGEMM_SOURCE
fi

# Print everything needed to interpret a measurement later.
print_provenance() {
  echo "date            $(date --iso-8601=seconds)"
  echo "job             $SLURM_JOB_ID on $(hostname -s)"
  echo "source          $(cat SOURCE_VERSION)"
  echo "nvcc            $(nvcc --version | sed -n 's/.*, V//p')"
  echo "gcc             $(gcc -dumpfullversion)"
  print_gpu_state
}

# Clocks, temperature and throttle reasons change during a run. Recording them
# before and after shows whether the GPU was slowed down.
print_gpu_state() {
  nvidia-smi --format=csv --query-gpu=name,uuid,driver_version,memory.total,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,clocks_event_reasons.active
}
