CXX := g++
MPICXX ?= mpic++
CXXFLAGS += -std=c++20 -Wall -pthread
OPTFLAGS := -O3
OPENMP_FLAGS := -fopenmp

COMMON_SRC := hashjoin_common.cpp
SEQ_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp hashjoin_par_impl.cpp main_seq.cpp
PAR_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp hashjoin_par_impl.cpp main_par.cpp
OMP_LOOP_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp hashjoin_par_impl.cpp hashjoin_omp_loop_impl.cpp main_omp_loop.cpp
OMP_TASK_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp hashjoin_par_impl.cpp hashjoin_omp_task_impl.cpp main_omp_task.cpp
MPI_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp hashjoin_par_impl.cpp hashjoin_mpi_impl.cpp main_mpi.cpp

TARGET_SEQ := hashjoin_seq
TARGET_PARALLEL := hashjoin_parallel
TARGET_OMP_LOOP := hashjoin_omp_loop
TARGET_OMP_TASK := hashjoin_omp_task
TARGET_MPI := hashjoin_mpi

THREAD_POW2 ?= 2 4 8 16 32 64 128 256
PARTITIONS ?= 1024
SEED ?= 42
MAX_KEY ?= 10000000

# Workload controls.
WORKLOAD ?= uniform
HOT_PARTITIONS ?= 16
SKEW_PERCENT ?= 80
SKEW_ARGS := -workload skewed -hot-partitions $(HOT_PARTITIONS) -skew-percent $(SKEW_PERCENT)

# Weak scalability: keep the work per thread constant while increasing threads.
WEAK_NR_PER_THREAD ?= 400000
WEAK_NS_PER_THREAD ?= 400000

# Strong scalability: keep the total problem size fixed while increasing threads.
STRONG_NR ?= 60000000
STRONG_NS ?= 60000000

.PHONY: all seq parallel omp_loop omp_task mpi clean \
        run_seq_small run_par_small_verify run_omp_loop_small_verify run_omp_task_small_verify run_mpi_small_verify \
        run_seq_small_skewed_verify run_par_small_skewed_verify run_omp_loop_small_skewed_verify run_omp_task_small_skewed_verify run_mpi_small_skewed_verify \
        run_strong_scalability run_weak_scalability \
        run_omp_loop_strong_scalability run_omp_loop_weak_scalability \
        run_omp_task_strong_scalability run_omp_task_weak_scalability \
        run_skewed_strong_scalability run_skewed_weak_scalability \
        run_omp_loop_skewed_strong_scalability run_omp_loop_skewed_weak_scalability \
        run_omp_task_skewed_strong_scalability run_omp_task_skewed_weak_scalability \
        run_scalability_experiments run_skewed_scalability_experiments

all: seq parallel omp_loop omp_task mpi

seq:
	$(CXX) $(CXXFLAGS) $(OPTFLAGS) $(SEQ_SRC) -o $(TARGET_SEQ)

parallel:
	$(CXX) $(CXXFLAGS) $(OPTFLAGS) -DHASHJOIN_HAS_PARALLEL $(PAR_SRC) -o $(TARGET_PARALLEL)

omp_loop:
	$(CXX) $(CXXFLAGS) $(OPTFLAGS) $(OPENMP_FLAGS) -DHASHJOIN_HAS_OPENMP_LOOP $(OMP_LOOP_SRC) -o $(TARGET_OMP_LOOP)

omp_task:
	$(CXX) $(CXXFLAGS) $(OPTFLAGS) $(OPENMP_FLAGS) -DHASHJOIN_HAS_OPENMP_TASK $(OMP_TASK_SRC) -o $(TARGET_OMP_TASK)

mpi:
	$(MPICXX) $(CXXFLAGS) $(OPTFLAGS) -DHASHJOIN_HAS_MPI $(MPI_SRC) -o $(TARGET_MPI)

# ---------------------------------------------------------
# CORRECTNESS TARGETS
# ---------------------------------------------------------

run_seq_small: seq
	./$(TARGET_SEQ) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -verify $(DIST_ARGS)

run_par_small_verify: parallel
	./$(TARGET_PARALLEL) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -t 4 -verify $(DIST_ARGS)

run_omp_loop_small_verify: omp_loop
	./$(TARGET_OMP_LOOP) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -t 4 -verify $(DIST_ARGS)

run_omp_task_small_verify: omp_task
	./$(TARGET_OMP_TASK) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -t 4 -verify $(DIST_ARGS)

run_mpi_small_verify: mpi
	mpirun -np 4 ./$(TARGET_MPI) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -verify $(DIST_ARGS)

run_seq_small_skewed_verify: seq
	./$(TARGET_SEQ) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 $(SKEW_ARGS) -verify $(DIST_ARGS)

run_par_small_skewed_verify: parallel
	./$(TARGET_PARALLEL) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -t 4 $(SKEW_ARGS) -verify $(DIST_ARGS)

run_omp_loop_small_skewed_verify: omp_loop
	./$(TARGET_OMP_LOOP) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -t 4 $(SKEW_ARGS) -verify $(DIST_ARGS)

run_omp_task_small_skewed_verify: omp_task
	./$(TARGET_OMP_TASK) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -t 4 $(SKEW_ARGS) -verify $(DIST_ARGS)

run_mpi_small_skewed_verify: mpi
	mpirun -np 4 ./$(TARGET_MPI) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 $(SKEW_ARGS) -verify $(DIST_ARGS)

# ---------------------------------------------------------
# C++ THREADS BENCHMARKS: UNIFORM WORKLOAD
# ---------------------------------------------------------

run_strong_scalability: seq parallel
	@echo "=========================================================="
	@echo "STARTING C++ THREADS STRONG SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Pure Sequential Baseline (for true speedup calculation) ==="
	./$(TARGET_SEQ) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		echo ""; \
		echo "=== C++ threads strong scalability: threads=$$t nr=$(STRONG_NR) ns=$(STRONG_NS) p=$(PARTITIONS) ==="; \
		./$(TARGET_PARALLEL) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(DIST_ARGS); \
	done

run_weak_scalability: seq parallel
	@echo "=========================================================="
	@echo "STARTING C++ THREADS WEAK SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Weak scalability baseline: threads=1 nr=$(WEAK_NR_PER_THREAD) ns=$(WEAK_NS_PER_THREAD) p=$(PARTITIONS) ==="
	./$(TARGET_SEQ) -nr $(WEAK_NR_PER_THREAD) -ns $(WEAK_NS_PER_THREAD) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		nr=`expr $(WEAK_NR_PER_THREAD) \* $$t`; \
		ns=`expr $(WEAK_NS_PER_THREAD) \* $$t`; \
		echo ""; \
		echo "=== C++ threads weak scalability: threads=$$t nr=$$nr ns=$$ns p=$(PARTITIONS) ==="; \
		./$(TARGET_PARALLEL) -nr $$nr -ns $$ns -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(DIST_ARGS); \
	done

# ---------------------------------------------------------
# OPENMP LOOP BENCHMARKS: UNIFORM WORKLOAD
# ---------------------------------------------------------

run_omp_loop_strong_scalability: seq omp_loop
	@echo "=========================================================="
	@echo "STARTING OPENMP LOOP STRONG SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Pure Sequential Baseline (for true speedup calculation) ==="
	./$(TARGET_SEQ) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		echo ""; \
		echo "=== OpenMP loop strong scalability: threads=$$t nr=$(STRONG_NR) ns=$(STRONG_NS) p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_LOOP) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(DIST_ARGS); \
	done

run_omp_loop_weak_scalability: seq omp_loop
	@echo "=========================================================="
	@echo "STARTING OPENMP LOOP WEAK SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Weak scalability baseline: threads=1 nr=$(WEAK_NR_PER_THREAD) ns=$(WEAK_NS_PER_THREAD) p=$(PARTITIONS) ==="
	./$(TARGET_SEQ) -nr $(WEAK_NR_PER_THREAD) -ns $(WEAK_NS_PER_THREAD) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		nr=`expr $(WEAK_NR_PER_THREAD) \* $$t`; \
		ns=`expr $(WEAK_NS_PER_THREAD) \* $$t`; \
		echo ""; \
		echo "=== OpenMP loop weak scalability: threads=$$t nr=$$nr ns=$$ns p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_LOOP) -nr $$nr -ns $$ns -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(DIST_ARGS); \
	done

# ---------------------------------------------------------
# OPENMP TASK BENCHMARKS: UNIFORM WORKLOAD
# ---------------------------------------------------------

run_omp_task_strong_scalability: seq omp_task
	@echo "=========================================================="
	@echo "STARTING OPENMP TASK STRONG SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Pure Sequential Baseline (for true speedup calculation) ==="
	./$(TARGET_SEQ) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		echo ""; \
		echo "=== OpenMP task strong scalability: threads=$$t nr=$(STRONG_NR) ns=$(STRONG_NS) p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_TASK) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(DIST_ARGS); \
	done

run_omp_task_weak_scalability: seq omp_task
	@echo "=========================================================="
	@echo "STARTING OPENMP TASK WEAK SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Weak scalability baseline: threads=1 nr=$(WEAK_NR_PER_THREAD) ns=$(WEAK_NS_PER_THREAD) p=$(PARTITIONS) ==="
	./$(TARGET_SEQ) -nr $(WEAK_NR_PER_THREAD) -ns $(WEAK_NS_PER_THREAD) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		nr=`expr $(WEAK_NR_PER_THREAD) \* $$t`; \
		ns=`expr $(WEAK_NS_PER_THREAD) \* $$t`; \
		echo ""; \
		echo "=== OpenMP task weak scalability: threads=$$t nr=$$nr ns=$$ns p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_TASK) -nr $$nr -ns $$ns -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(DIST_ARGS); \
	done

# ---------------------------------------------------------
# SKEWED WORKLOAD BENCHMARKS
# ---------------------------------------------------------

run_skewed_strong_scalability: seq parallel
	@echo "=========================================================="
	@echo "STARTING C++ THREADS SKEWED STRONG SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Pure Sequential Baseline, skewed workload ==="
	./$(TARGET_SEQ) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(SKEW_ARGS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		echo ""; \
		echo "=== C++ threads skewed strong scalability: threads=$$t nr=$(STRONG_NR) ns=$(STRONG_NS) p=$(PARTITIONS) ==="; \
		./$(TARGET_PARALLEL) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(SKEW_ARGS) $(DIST_ARGS); \
	done

run_skewed_weak_scalability: seq parallel
	@echo "=========================================================="
	@echo "STARTING C++ THREADS SKEWED WEAK SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Weak scalability baseline, skewed workload: threads=1 nr=$(WEAK_NR_PER_THREAD) ns=$(WEAK_NS_PER_THREAD) p=$(PARTITIONS) ==="
	./$(TARGET_SEQ) -nr $(WEAK_NR_PER_THREAD) -ns $(WEAK_NS_PER_THREAD) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(SKEW_ARGS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		nr=`expr $(WEAK_NR_PER_THREAD) \* $$t`; \
		ns=`expr $(WEAK_NS_PER_THREAD) \* $$t`; \
		echo ""; \
		echo "=== C++ threads skewed weak scalability: threads=$$t nr=$$nr ns=$$ns p=$(PARTITIONS) ==="; \
		./$(TARGET_PARALLEL) -nr $$nr -ns $$ns -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(SKEW_ARGS) $(DIST_ARGS); \
	done

run_omp_loop_skewed_strong_scalability: seq omp_loop
	@echo "=========================================================="
	@echo "STARTING OPENMP LOOP SKEWED STRONG SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Pure Sequential Baseline, skewed workload ==="
	./$(TARGET_SEQ) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(SKEW_ARGS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		echo ""; \
		echo "=== OpenMP loop skewed strong scalability: threads=$$t nr=$(STRONG_NR) ns=$(STRONG_NS) p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_LOOP) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(SKEW_ARGS) $(DIST_ARGS); \
	done

run_omp_loop_skewed_weak_scalability: seq omp_loop
	@echo "=========================================================="
	@echo "STARTING OPENMP LOOP SKEWED WEAK SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Weak scalability baseline, skewed workload: threads=1 nr=$(WEAK_NR_PER_THREAD) ns=$(WEAK_NS_PER_THREAD) p=$(PARTITIONS) ==="
	./$(TARGET_SEQ) -nr $(WEAK_NR_PER_THREAD) -ns $(WEAK_NS_PER_THREAD) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(SKEW_ARGS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		nr=`expr $(WEAK_NR_PER_THREAD) \* $$t`; \
		ns=`expr $(WEAK_NS_PER_THREAD) \* $$t`; \
		echo ""; \
		echo "=== OpenMP loop skewed weak scalability: threads=$$t nr=$$nr ns=$$ns p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_LOOP) -nr $$nr -ns $$ns -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(SKEW_ARGS) $(DIST_ARGS); \
	done

run_omp_task_skewed_strong_scalability: seq omp_task
	@echo "=========================================================="
	@echo "STARTING OPENMP TASK SKEWED STRONG SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Pure Sequential Baseline, skewed workload ==="
	./$(TARGET_SEQ) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(SKEW_ARGS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		echo ""; \
		echo "=== OpenMP task skewed strong scalability: threads=$$t nr=$(STRONG_NR) ns=$(STRONG_NS) p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_TASK) -nr $(STRONG_NR) -ns $(STRONG_NS) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(SKEW_ARGS) $(DIST_ARGS); \
	done

run_omp_task_skewed_weak_scalability: seq omp_task
	@echo "=========================================================="
	@echo "STARTING OPENMP TASK SKEWED WEAK SCALABILITY EXPERIMENT"
	@echo "=========================================================="
	@echo ""
	@echo "=== Weak scalability baseline, skewed workload: threads=1 nr=$(WEAK_NR_PER_THREAD) ns=$(WEAK_NS_PER_THREAD) p=$(PARTITIONS) ==="
	./$(TARGET_SEQ) -nr $(WEAK_NR_PER_THREAD) -ns $(WEAK_NS_PER_THREAD) -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) $(SKEW_ARGS) $(DIST_ARGS)
	@for t in $(THREAD_POW2); do \
		nr=`expr $(WEAK_NR_PER_THREAD) \* $$t`; \
		ns=`expr $(WEAK_NS_PER_THREAD) \* $$t`; \
		echo ""; \
		echo "=== OpenMP task skewed weak scalability: threads=$$t nr=$$nr ns=$$ns p=$(PARTITIONS) ==="; \
		./$(TARGET_OMP_TASK) -nr $$nr -ns $$ns -seed $(SEED) -max-key $(MAX_KEY) -p $(PARTITIONS) -t $$t $(SKEW_ARGS) $(DIST_ARGS); \
	done

run_scalability_experiments: run_strong_scalability run_weak_scalability run_omp_loop_strong_scalability run_omp_loop_weak_scalability run_omp_task_strong_scalability run_omp_task_weak_scalability
run_skewed_scalability_experiments: run_skewed_strong_scalability run_skewed_weak_scalability run_omp_loop_skewed_strong_scalability run_omp_loop_skewed_weak_scalability run_omp_task_skewed_strong_scalability run_omp_task_skewed_weak_scalability

clean:
	rm -f $(TARGET_SEQ) $(TARGET_PARALLEL) $(TARGET_OMP_LOOP) $(TARGET_OMP_TASK) $(TARGET_MPI)
