# SPM Module 4 - MPI Partitioned Hash Join

This folder contains the source code and scripts for Module 4 of the SPM modular project: a distributed-memory MPI implementation of the partitioned hash join with duplicates.

## Build

Build both binaries:

```bash
make
```

Build only one version:

```bash
make seq
make mpi
```

Clean binaries:

```bash
make clean
```

## Correctness checks

Uniform workload:

```bash
make run_seq_small_verify
make run_mpi_small_verify
```

Skewed workload:

```bash
make run_seq_small_skewed_verify
make run_mpi_small_skewed_verify
```

The `-verify` option is intended for correctness tests.

## Manual run examples

Sequential baseline:

```bash
./hashjoin_seq -nr 60000000 -ns 60000000 -seed 42 -max-key 10000000 -p 1024
```

MPI run on 1 node and 32 ranks:

```bash
srun --mpi=pmix -N 1 -n 32 ./hashjoin_mpi -nr 60000000 -ns 60000000 -seed 42 -max-key 10000000 -p 1024
```

## Experiment scripts

To run all uniform experiments:

```bash
bash scripts/submit_mpi_uniform_experiments.sh
```

To run all skewed experiments:

```bash
bash scripts/submit_mpi_skewed_experiments.sh
```

The scripts run the required configurations on:

```text
1, 2, 4, and 8 nodes
```

By default, they use:

```text
32 MPI ranks per node
```

This can be changed, for example:

```bash
TASKS_PER_NODE=16 NODES_LIST="1 2 4 8" bash scripts/submit_mpi_uniform_experiments.sh
```

## Output files

All outputs are written to:

```text
results/
```
