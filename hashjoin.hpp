#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct Record {
    std::uint64_t key{};
};

struct ProfilingTimers {
    double histogram = 0.0;
    double prefix_sum = 0.0;
    double scatter = 0.0;
    double local_join = 0.0;
};

struct MpiProfilingTimers {
    double generation = 0.0;
    double local_classification = 0.0;
    double communication = 0.0;
    double local_repartition = 0.0;
    double local_join = 0.0;
    double reduction = 0.0;
    double total = 0.0;
};


// ------------------------------------------------------------
// Partitioned relation metadata
// ------------------------------------------------------------
//
// This stores:
//   - the partitioned array
//   - the begin offset of each partition
//   - the end offset of each partition
//
// So partition p is data[begin[p] .. end[p]).
//
struct PartitionedRelation {
    std::vector<Record> data;
    std::vector<std::size_t> begin;
    std::vector<std::size_t> end;
};


// ------------------------------------------------------------
// Join result
// ------------------------------------------------------------
struct JoinResult {
    std::uint64_t join_count = 0;
    std::uint64_t checksum1 = 0;
    std::uint64_t checksum2 = 0;
};

bool read_arg_u64(int argc, char** argv, const std::string& name, std::uint64_t& out);
bool read_arg_string(int argc, char** argv, const std::string& name, std::string& out);
bool has_flag(int argc, char** argv, const std::string& name);
void usage(const char* prog);
bool is_power_of_two(std::uint32_t x);

std::uint64_t splitmix64_mix(std::uint64_t x);
std::uint64_t splitmix64(std::uint64_t x);
std::uint64_t splitmix64_next(std::uint64_t& state);

std::vector<Record> generate_relation(std::size_t n, std::uint64_t seed, std::uint64_t max_key);
std::vector<Record> generate_relation_skewed(std::size_t n,
                                             std::uint64_t seed,
                                             std::uint64_t max_key,
                                             std::uint32_t p,
                                             std::uint32_t hot_partitions,
                                             std::uint32_t skew_percent);
std::uint32_t compute_partition_id(std::uint64_t key, std::uint32_t p);




std::vector<std::size_t> compute_histogram(const std::vector<Record>& rel, std::uint32_t p);
std::vector<std::size_t> exclusive_prefix_sum(const std::vector<std::size_t>& hist);
std::vector<Record> scatter_partitioned(const std::vector<Record>& rel,
                                        std::uint32_t p,
                                        const std::vector<std::size_t>& begin);

PartitionedRelation partition_relation(const std::vector<Record>& rel, std::uint32_t p, ProfilingTimers& timers);
JoinResult join_one_partition(const PartitionedRelation& r_part, const PartitionedRelation& s_part, std::uint32_t pid);
JoinResult partitioned_hash_join_sequential(const std::vector<Record>& r,
                                            const std::vector<Record>& s,
                                            std::uint32_t p,
                                            ProfilingTimers& timers);
JoinResult partitioned_hash_join_parallel(const std::vector<Record>& r,
                                          const std::vector<Record>& s,
                                          std::uint32_t p,
                                          std::uint32_t num_threads,
                                          ProfilingTimers& timers);
JoinResult naive_join_verifier(const std::vector<Record>& r, const std::vector<Record>& s);

JoinResult partitioned_hash_join_omp_task(const std::vector<Record>& r,
                                           const std::vector<Record>& s,
                                           std::uint32_t p,
                                           std::uint32_t num_threads,
                                           ProfilingTimers& timers);
JoinResult partitioned_hash_join_omp_loop(const std::vector<Record>& r,
                                           const std::vector<Record>& s,
                                           std::uint32_t p,
                                           std::uint32_t num_threads,
                                           ProfilingTimers& timers);

int run_hashjoin_main(int argc, char** argv, const std::string& mode);
int run_hashjoin_mpi_main(int argc, char** argv);
