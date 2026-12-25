# Raw benchmark results

One directory per Slurm job. `provenance.txt` holds the commit, tool versions
and GPU state; each CSV row also names the GPU and commit. Files are never edited.

| Job | Content |
|---|---|
| 30233409, 30233410 | A100 80 GB baselines (`bench_baselines`): native DGEMM, cuBLAS INT8, memory bandwidth. Same program on two different GPUs |
