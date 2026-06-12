CXX ?= g++
MPICXX ?= mpic++

CXXFLAGS ?= -std=c++20 -O3 -Wall

COMMON_SRC := hashjoin_common.cpp
SEQ_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp main_seq.cpp
MPI_SRC := $(COMMON_SRC) hashjoin_seq_impl.cpp hashjoin_mpi_impl.cpp main_mpi.cpp

TARGET_SEQ := hashjoin_seq
TARGET_MPI := hashjoin_mpi

HOT_PARTITIONS ?= 16
SKEW_PERCENT ?= 80
SKEW_ARGS := -workload skewed -hot-partitions $(HOT_PARTITIONS) -skew-percent $(SKEW_PERCENT)

.PHONY: all seq mpi clean \
        run_seq_small_verify run_mpi_small_verify \
        run_seq_small_skewed_verify run_mpi_small_skewed_verify

all: seq mpi

seq:
	$(CXX) $(CXXFLAGS) $(SEQ_SRC) -o $(TARGET_SEQ)

mpi:
	$(MPICXX) $(CXXFLAGS) -DHASHJOIN_HAS_MPI $(MPI_SRC) -o $(TARGET_MPI)


# ---------------------------------------------------------
# CORRECTNESS 
# ---------------------------------------------------------

run_seq_small_verify: seq
	./$(TARGET_SEQ) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -verify

run_mpi_small_verify: mpi
	mpirun -np 4 ./$(TARGET_MPI) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 -verify

run_seq_small_skewed_verify: seq
	./$(TARGET_SEQ) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 $(SKEW_ARGS) -verify

run_mpi_small_skewed_verify: mpi
	mpirun -np 4 ./$(TARGET_MPI) -nr 500 -ns 500 -seed 42 -max-key 500 -p 64 $(SKEW_ARGS) -verify

clean:
	rm -f $(TARGET_SEQ) $(TARGET_MPI)