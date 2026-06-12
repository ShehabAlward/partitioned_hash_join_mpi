#!/usr/bin/env bash
#SBATCH --job-name=spm_mpi_strong_skew
#SBATCH --output=results/slurm_mpi_strong_skewed_%N_%j.out
#SBATCH --error=results/slurm_mpi_strong_skewed_%N_%j.err
#SBATCH --time=00:30:00
#SBATCH --exclusive

set -euo pipefail

mkdir -p results

export OMP_NUM_THREADS=1

PARTITIONS=${PARTITIONS:-1024}
SEED=${SEED:-42}
MAX_KEY=${MAX_KEY:-10000000}
STRONG_NR=${STRONG_NR:-60000000}
STRONG_NS=${STRONG_NS:-60000000}
HOT_PARTITIONS=${HOT_PARTITIONS:-16}
SKEW_PERCENT=${SKEW_PERCENT:-80}

NODES=${SLURM_JOB_NUM_NODES}
RANKS=${SLURM_NTASKS}
TPN=${SLURM_NTASKS_PER_NODE:-unknown}

OUT="results/mpi_strong_skewed_nodes${NODES}_ranks${RANKS}_job${SLURM_JOB_ID}.txt"

{
  echo "============================================================"
  echo "SPM Module 4 - MPI strong scaling, skewed workload"
  echo "Nodes               : ${NODES}"
  echo "MPI ranks           : ${RANKS}"
  echo "Ranks per node      : ${TPN}"
  echo "NR                  : ${STRONG_NR}"
  echo "NS                  : ${STRONG_NS}"
  echo "Partitions          : ${PARTITIONS}"
  echo "Hot partitions      : ${HOT_PARTITIONS}"
  echo "Skew percent        : ${SKEW_PERCENT}"
  echo "Seed                : ${SEED}"
  echo "Max key             : ${MAX_KEY}"
  echo "============================================================"
  echo

  echo "=== Building binaries ==="
  make seq mpi
  echo

  echo "=== Sequential baseline for speedup ==="
  ./hashjoin_seq -nr "${STRONG_NR}" -ns "${STRONG_NS}" -seed "${SEED}" -max-key "${MAX_KEY}" -p "${PARTITIONS}" \
    -workload skewed -hot-partitions "${HOT_PARTITIONS}" -skew-percent "${SKEW_PERCENT}"
  echo

  echo "=== MPI run ==="
  srun --mpi=pmix -N "${NODES}" -n "${RANKS}" ./hashjoin_mpi \
    -nr "${STRONG_NR}" -ns "${STRONG_NS}" -seed "${SEED}" -max-key "${MAX_KEY}" -p "${PARTITIONS}" \
    -workload skewed -hot-partitions "${HOT_PARTITIONS}" -skew-percent "${SKEW_PERCENT}"
} 2>&1 | tee "${OUT}"
