#!/usr/bin/env bash
#SBATCH --job-name=spm_mpi_weak_skew
#SBATCH --output=results/slurm_mpi_weak_skewed_%N_%j.out
#SBATCH --error=results/slurm_mpi_weak_skewed_%N_%j.err
#SBATCH --time=00:30:00
#SBATCH --exclusive

set -euo pipefail

mkdir -p results

export OMP_NUM_THREADS=1

PARTITIONS=${PARTITIONS:-1024}
SEED=${SEED:-42}
MAX_KEY=${MAX_KEY:-10000000}
WEAK_NR_PER_NODE=${WEAK_NR_PER_NODE:-10000000}
WEAK_NS_PER_NODE=${WEAK_NS_PER_NODE:-10000000}
HOT_PARTITIONS=${HOT_PARTITIONS:-16}
SKEW_PERCENT=${SKEW_PERCENT:-80}

NODES=${SLURM_JOB_NUM_NODES}
RANKS=${SLURM_NTASKS}
TPN=${SLURM_NTASKS_PER_NODE:-unknown}
NR=$((WEAK_NR_PER_NODE * NODES))
NS=$((WEAK_NS_PER_NODE * NODES))

OUT="results/mpi_weak_skewed_nodes${NODES}_ranks${RANKS}_job${SLURM_JOB_ID}.txt"

{
  echo "============================================================"
  echo "SPM Module 4 - MPI weak scaling, skewed workload"
  echo "Nodes               : ${NODES}"
  echo "MPI ranks           : ${RANKS}"
  echo "Ranks per node      : ${TPN}"
  echo "NR per node         : ${WEAK_NR_PER_NODE}"
  echo "NS per node         : ${WEAK_NS_PER_NODE}"
  echo "Total NR            : ${NR}"
  echo "Total NS            : ${NS}"
  echo "Partitions          : ${PARTITIONS}"
  echo "Hot partitions      : ${HOT_PARTITIONS}"
  echo "Skew percent        : ${SKEW_PERCENT}"
  echo "Seed                : ${SEED}"
  echo "Max key             : ${MAX_KEY}"
  echo "============================================================"
  echo

  echo "=== Building binaries ==="
  make mpi
  echo

  echo "=== MPI run ==="
  srun --mpi=pmix -N "${NODES}" -n "${RANKS}" ./hashjoin_mpi \
    -nr "${NR}" -ns "${NS}" -seed "${SEED}" -max-key "${MAX_KEY}" -p "${PARTITIONS}" \
    -workload skewed -hot-partitions "${HOT_PARTITIONS}" -skew-percent "${SKEW_PERCENT}"
} 2>&1 | tee "${OUT}"
