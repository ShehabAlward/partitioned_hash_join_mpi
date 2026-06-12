#!/usr/bin/env bash
set -euo pipefail

TASKS_PER_NODE=${TASKS_PER_NODE:-32}
NODES_LIST=${NODES_LIST:-"1 2 4 8"}

mkdir -p results

for nodes in ${NODES_LIST}; do

  # Submit the strong-scaling job for the current number of nodes
  echo "Submitting uniform strong-scaling job: nodes=${nodes}, tasks_per_node=${TASKS_PER_NODE}"
  sbatch --nodes="${nodes}" --ntasks-per-node="${TASKS_PER_NODE}" scripts/run_mpi_strong_uniform_one.sh

  # Submit the weak-scaling job for the current number of nodes
  echo "Submitting uniform weak-scaling job: nodes=${nodes}, tasks_per_node=${TASKS_PER_NODE}"
  sbatch --nodes="${nodes}" --ntasks-per-node="${TASKS_PER_NODE}" scripts/run_mpi_weak_uniform_one.sh

done
