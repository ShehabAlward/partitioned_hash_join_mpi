#include "hashjoin.hpp"

#include <mpi.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kRelationSSeedXor = 0xdeadebdecdeedef1ULL;
constexpr std::uint64_t kSplitmixIncrement = 0x9e3779b97f4a7c15ULL;

bool same_join_result(const JoinResult& a, const JoinResult& b) {
    return a.join_count == b.join_count &&
           a.checksum1 == b.checksum1 &&
           a.checksum2 == b.checksum2;
}

void print_join_result(std::ostream& os, const std::string& name, const JoinResult& r) {
    os << name
       << " join_count=" << r.join_count
       << " checksum1=" << r.checksum1
       << " checksum2=" << r.checksum2
       << '\n';
}

std::size_t checked_u64_to_size(std::uint64_t value, const char* name, int rank) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
        if (rank == 0) {
            std::cerr << "Error: " << name << " is too large for size_t on this platform.\n";
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return static_cast<std::size_t>(value);
}

std::pair<std::size_t, std::size_t> local_range(std::size_t n, int rank, int world_size) {
    const std::size_t p = static_cast<std::size_t>(world_size);
    const std::size_t r = static_cast<std::size_t>(rank);
    const std::size_t base = n / p;
    const std::size_t rem = n % p;
    const std::size_t begin = r * base + std::min<std::size_t>(r, rem);
    const std::size_t count = base + (r < rem ? 1U : 0U);
    return {begin, count};
}

std::uint64_t uniform_key_at(std::uint64_t global_index,
                             std::uint64_t seed,
                             std::uint64_t max_key) {
    if (max_key == 0) {
        return 0ULL;
    }

    // This is exactly equivalent to generate_relation(...), whose i-th output is
    // splitmix64_mix(seed + (i + 1) * kSplitmixIncrement) % max_key.
    const std::uint64_t state = seed + (global_index + 1ULL) * kSplitmixIncrement;
    return splitmix64_mix(state) % max_key;
}

std::vector<Record> generate_relation_range_uniform(std::size_t global_begin,
                                                    std::size_t local_count,
                                                    std::uint64_t seed,
                                                    std::uint64_t max_key) {
    std::vector<Record> out(local_count);
    for (std::size_t i = 0; i < local_count; ++i) {
        out[i].key = uniform_key_at(static_cast<std::uint64_t>(global_begin + i), seed, max_key);
    }
    return out;
}

std::uint64_t make_key_for_low_partition_mpi(std::uint32_t pid,
                                             std::uint64_t random_value,
                                             std::uint64_t max_key,
                                             std::uint32_t p) {
    const std::uint64_t upper = std::min<std::uint64_t>(max_key, 1ULL << 32);
    const std::uint64_t count = ((upper - 1ULL - pid) / p) + 1ULL;
    return static_cast<std::uint64_t>(pid) + (random_value % count) * static_cast<std::uint64_t>(p);
}

std::vector<Record> generate_relation_range_skewed(std::size_t global_begin,
                                                   std::size_t local_count,
                                                   std::uint64_t seed,
                                                   std::uint64_t max_key,
                                                   std::uint32_t p,
                                                   std::uint32_t hot_partitions,
                                                   std::uint32_t skew_percent) {
    std::vector<Record> out(local_count);
    if (max_key == 0 || p == 0) {
        return out;
    }

    const std::uint64_t upper = std::min<std::uint64_t>(max_key, 1ULL << 32);
    const std::uint32_t effective_hot = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1ULL,
            std::min<std::uint64_t>({static_cast<std::uint64_t>(hot_partitions),
                                     static_cast<std::uint64_t>(p),
                                     upper})));
    const std::uint32_t effective_skew = std::min<std::uint32_t>(skew_percent, 100U);

    // The skewed generator consumes a variable number of random values per record.
    // To preserve exactly the Module 3 dataset, each rank advances the same stateful
    // generator up to its first global index, then stores only its local slice.
    std::uint64_t state = seed;
    const std::size_t global_end = global_begin + local_count;
    std::size_t out_pos = 0;

    for (std::size_t i = 0; i < global_end; ++i) {
        const bool choose_hot = (splitmix64_next(state) % 100U) < effective_skew;
        std::uint64_t key = 0;

        if (choose_hot) {
            const std::uint32_t hot_pid = static_cast<std::uint32_t>(splitmix64_next(state) % effective_hot);
            key = make_key_for_low_partition_mpi(hot_pid, splitmix64_next(state), max_key, p);
        } else {
            key = splitmix64_next(state) % max_key;
        }

        if (i >= global_begin) {
            out[out_pos++].key = key;
        }
    }

    return out;
}

std::vector<Record> generate_relation_range(std::size_t global_begin,
                                            std::size_t local_count,
                                            std::uint64_t seed,
                                            std::uint64_t max_key,
                                            std::uint32_t p,
                                            const std::string& workload,
                                            std::uint32_t hot_partitions,
                                            std::uint32_t skew_percent) {
    if (workload == "skewed") {
        return generate_relation_range_skewed(global_begin, local_count, seed, max_key,
                                              p, hot_partitions, skew_percent);
    }
    return generate_relation_range_uniform(global_begin, local_count, seed, max_key);
}

std::uint32_t owner_rank_for_partition(std::uint32_t pid, int world_size) {
    return static_cast<std::uint32_t>(pid % static_cast<std::uint32_t>(world_size));
}

std::vector<Record> keys_to_records(const std::vector<std::uint64_t>& keys) {
    std::vector<Record> records(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i) {
        records[i].key = keys[i];
    }
    return records;
}

std::vector<Record> redistribute_relation_by_partition_owner(const std::vector<Record>& local_relation,
                                                             std::uint32_t p,
                                                             int world_size,
                                                             MpiProfilingTimers& timers) {
    double t0 = MPI_Wtime();

    std::vector<int> send_counts(world_size, 0);
    for (const Record& rec : local_relation) {
        const std::uint32_t pid = compute_partition_id(rec.key, p);
        const int dst = static_cast<int>(owner_rank_for_partition(pid, world_size));
        ++send_counts[dst];
    }

    double t1 = MPI_Wtime();
    timers.local_classification += (t1 - t0);

    std::vector<int> recv_counts(world_size, 0);
    t0 = MPI_Wtime();
    MPI_Alltoall(send_counts.data(), 1, MPI_INT,
                 recv_counts.data(), 1, MPI_INT,
                 MPI_COMM_WORLD);
    t1 = MPI_Wtime();
    timers.communication += (t1 - t0);

    t0 = MPI_Wtime();

    std::vector<int> send_displs(world_size, 0);
    std::vector<int> recv_displs(world_size, 0);
    for (int i = 1; i < world_size; ++i) {
        send_displs[i] = send_displs[i - 1] + send_counts[i - 1];
        recv_displs[i] = recv_displs[i - 1] + recv_counts[i - 1];
    }

    const int total_send_int = std::accumulate(send_counts.begin(), send_counts.end(), 0);
    const int total_recv_int = std::accumulate(recv_counts.begin(), recv_counts.end(), 0);

    std::vector<std::uint64_t> send_keys(static_cast<std::size_t>(total_send_int));
    std::vector<int> cursor = send_displs;

    for (const Record& rec : local_relation) {
        const std::uint32_t pid = compute_partition_id(rec.key, p);
        const int dst = static_cast<int>(owner_rank_for_partition(pid, world_size));
        send_keys[static_cast<std::size_t>(cursor[dst]++)] = rec.key;
    }

    t1 = MPI_Wtime();
    timers.local_classification += (t1 - t0);

    std::vector<std::uint64_t> recv_keys(static_cast<std::size_t>(total_recv_int));

    t0 = MPI_Wtime();
    MPI_Alltoallv(send_keys.data(), send_counts.data(), send_displs.data(), MPI_UINT64_T,
                  recv_keys.data(), recv_counts.data(), recv_displs.data(), MPI_UINT64_T,
                  MPI_COMM_WORLD);
    t1 = MPI_Wtime();
    timers.communication += (t1 - t0);

    return keys_to_records(recv_keys);
}

JoinResult local_join_owned_partitions(const PartitionedRelation& r_part,
                                       const PartitionedRelation& s_part,
                                       std::uint32_t p,
                                       int rank,
                                       int world_size) {
    JoinResult local{};

    for (std::uint32_t pid = 0; pid < p; ++pid) {
        if (static_cast<int>(owner_rank_for_partition(pid, world_size)) != rank) {
            continue;
        }

        const JoinResult part = join_one_partition(r_part, s_part, pid);
        local.join_count += part.join_count;
        local.checksum1 += part.checksum1;
        local.checksum2 += part.checksum2;
    }

    return local;
}

JoinResult reduce_join_result_to_root(const JoinResult& local,
                                      int root,
                                      MpiProfilingTimers& timers) {
    JoinResult global{};

    const std::uint64_t local_values[3] = {
        local.join_count,
        local.checksum1,
        local.checksum2
    };
    std::uint64_t global_values[3] = {0ULL, 0ULL, 0ULL};

    const double t0 = MPI_Wtime();
    MPI_Reduce(local_values, global_values, 3, MPI_UINT64_T, MPI_SUM, root, MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();
    timers.reduction += (t1 - t0);

    global.join_count = global_values[0];
    global.checksum1 = global_values[1];
    global.checksum2 = global_values[2];
    return global;
}

JoinResult partitioned_hash_join_mpi_local(const std::vector<Record>& local_r,
                                           const std::vector<Record>& local_s,
                                           std::uint32_t p,
                                           int rank,
                                           int world_size,
                                           MpiProfilingTimers& timers) {
    const std::vector<Record> redistributed_r =
        redistribute_relation_by_partition_owner(local_r, p, world_size, timers);
    const std::vector<Record> redistributed_s =
        redistribute_relation_by_partition_owner(local_s, p, world_size, timers);

    ProfilingTimers repartition_timers{};
    double t0 = MPI_Wtime();
    const PartitionedRelation r_part = partition_relation(redistributed_r, p, repartition_timers);
    const PartitionedRelation s_part = partition_relation(redistributed_s, p, repartition_timers);
    double t1 = MPI_Wtime();
    timers.local_repartition += (t1 - t0);

    t0 = MPI_Wtime();
    const JoinResult local_result = local_join_owned_partitions(r_part, s_part, p, rank, world_size);
    t1 = MPI_Wtime();
    timers.local_join += (t1 - t0);

    return reduce_join_result_to_root(local_result, 0, timers);
}

MpiProfilingTimers reduce_timer_max(const MpiProfilingTimers& local) {
    double local_values[7] = {
        local.generation,
        local.local_classification,
        local.communication,
        local.local_repartition,
        local.local_join,
        local.reduction,
        local.total
    };
    double global_values[7] = {};

    MPI_Reduce(local_values, global_values, 7, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MpiProfilingTimers global{};
    global.generation = global_values[0];
    global.local_classification = global_values[1];
    global.communication = global_values[2];
    global.local_repartition = global_values[3];
    global.local_join = global_values[4];
    global.reduction = global_values[5];
    global.total = global_values[6];
    return global;
}

void print_mpi_report(const JoinResult& result,
                      const MpiProfilingTimers& timers,
                      std::size_t nr,
                      std::size_t ns,
                      std::uint64_t seed,
                      std::uint64_t max_key,
                      std::uint32_t p,
                      const std::string& workload,
                      std::uint32_t hot_partitions,
                      std::uint32_t skew_percent,
                      int world_size) {
    constexpr int label_width = 24;

    const auto print_line = [&](const char* label, const auto& value) {
        std::cout << "  " << std::left << std::setw(label_width) << label
                  << ": " << value << '\n';
    };
    const auto print_seconds = [&](const char* label, double value) {
        std::cout << "  " << std::left << std::setw(label_width) << label
                  << ": " << std::fixed << std::setprecision(6) << value << " s\n";
    };

    const double redistribution = timers.local_classification + timers.communication + timers.local_repartition;

    std::cout << "\n=== MPI Hash Join Report ===\n";
    print_line("Mode", "MPI");
    print_line("Relation R", nr);
    print_line("Relation S", ns);
    print_line("Partitions", p);
    print_line("MPI ranks", world_size);
    print_line("Partition owner", "pid % ranks");
    print_line("Seed", seed);
    print_line("Key range", std::string("[0, ") + std::to_string(max_key) + ")");
    print_line("Workload", workload);
    if (workload == "skewed") {
        print_line("Hot partitions", hot_partitions);
        print_line("Skew percent", std::to_string(skew_percent) + "%");
    }

    std::cout << "\nResults\n";
    print_line("Join count", result.join_count);
    print_line("Checksum 1", result.checksum1);
    print_line("Checksum 2", result.checksum2);
    print_seconds("Total measured time", timers.total);

    std::cout << "\nProfiling (max across ranks)\n";
    print_seconds("Generation", timers.generation);
    print_seconds("Local classification", timers.local_classification);
    print_seconds("Communication", timers.communication);
    print_seconds("Local repartition", timers.local_repartition);
    print_seconds("Redistribution total", redistribution);
    print_seconds("Local join", timers.local_join);
    print_seconds("Final reduction", timers.reduction);

    std::cout << "\nCSV\n";
    std::cout << "mode,ranks,nr,ns,p,workload,total,redistribution,classification,communication,repartition,local_join,reduction,join_count,checksum1,checksum2\n";
    std::cout << "mpi," << world_size << ',' << nr << ',' << ns << ',' << p << ',' << workload << ','
              << std::fixed << std::setprecision(9)
              << timers.total << ',' << redistribution << ',' << timers.local_classification << ','
              << timers.communication << ',' << timers.local_repartition << ',' << timers.local_join << ','
              << timers.reduction << ',' << result.join_count << ',' << result.checksum1 << ','
              << result.checksum2 << '\n';
}

} // anonymous namespace

int run_hashjoin_mpi_main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    std::uint64_t nr = 0, ns = 0, seed = 0, max_key = 0, p_arg = 0;
    std::uint64_t hot_partitions_arg = 16;
    std::uint64_t skew_percent_arg = 80;
    std::string workload = "uniform";

    auto finalize_with_code = [](int code) {
        MPI_Finalize();
        return code;
    };

    if (!read_arg_u64(argc, argv, "-nr", nr) ||
        !read_arg_u64(argc, argv, "-ns", ns) ||
        !read_arg_u64(argc, argv, "-seed", seed) ||
        !read_arg_u64(argc, argv, "-max-key", max_key) ||
        !read_arg_u64(argc, argv, "-p", p_arg)) {
        if (rank == 0) {
            usage(argv[0]);
        }
        return finalize_with_code(1);
    }

    read_arg_string(argc, argv, "-workload", workload);
    read_arg_u64(argc, argv, "-hot-partitions", hot_partitions_arg);
    read_arg_u64(argc, argv, "-skew-percent", skew_percent_arg);

    int local_error = 0;
    if (workload != "uniform" && workload != "skewed") {
        if (rank == 0) std::cerr << "Error: workload must be either 'uniform' or 'skewed'.\n";
        local_error = 1;
    }
    if (hot_partitions_arg == 0) {
        if (rank == 0) std::cerr << "Error: -hot-partitions must be at least 1.\n";
        local_error = 1;
    }
    if (hot_partitions_arg > std::numeric_limits<std::uint32_t>::max()) {
        if (rank == 0) std::cerr << "Error: -hot-partitions is too large.\n";
        local_error = 1;
    }
    if (skew_percent_arg > 100) {
        if (rank == 0) std::cerr << "Error: -skew-percent must be in [0, 100].\n";
        local_error = 1;
    }
    if (p_arg > std::numeric_limits<std::uint32_t>::max()) {
        if (rank == 0) std::cerr << "Error: P too large.\n";
        local_error = 1;
    }

    int global_error = 0;
    MPI_Allreduce(&local_error, &global_error, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (global_error != 0) {
        return finalize_with_code(1);
    }

    const std::uint32_t p = static_cast<std::uint32_t>(p_arg);
    const std::uint32_t hot_partitions = static_cast<std::uint32_t>(hot_partitions_arg);
    const std::uint32_t skew_percent = static_cast<std::uint32_t>(skew_percent_arg);
    const bool verify = has_flag(argc, argv, "-verify");

    if (!is_power_of_two(p)) {
        if (rank == 0) {
            std::cerr << "Error: in this implementation, P must be a power of two.\n";
        }
        return finalize_with_code(1);
    }

    const std::size_t NR = checked_u64_to_size(nr, "NR", rank);
    const std::size_t NS = checked_u64_to_size(ns, "NS", rank);

    const auto [r_begin, r_count] = local_range(NR, rank, world_size);
    const auto [s_begin, s_count] = local_range(NS, rank, world_size);

    MpiProfilingTimers local_timers{};
    double t0 = MPI_Wtime();
    const std::vector<Record> local_r = generate_relation_range(r_begin, r_count, seed, max_key,
                                                                p, workload, hot_partitions, skew_percent);
    const std::vector<Record> local_s = generate_relation_range(s_begin, s_count, seed ^ kRelationSSeedXor, max_key,
                                                                p, workload, hot_partitions, skew_percent);
    double t1 = MPI_Wtime();
    local_timers.generation = t1 - t0;

    MPI_Barrier(MPI_COMM_WORLD);
    const double total_t0 = MPI_Wtime();

    JoinResult global_result = partitioned_hash_join_mpi_local(local_r, local_s,
                                                               p, rank, world_size,
                                                               local_timers);

    MPI_Barrier(MPI_COMM_WORLD);
    const double total_t1 = MPI_Wtime();
    local_timers.total = total_t1 - total_t0;

    const MpiProfilingTimers global_timers = reduce_timer_max(local_timers);

    int validation_ok = 1;
    if (verify && rank == 0) {
        const bool use_skewed_workload = (workload == "skewed");
        const std::vector<Record> full_r = use_skewed_workload
            ? generate_relation_skewed(NR, seed, max_key, p, hot_partitions, skew_percent)
            : generate_relation(NR, seed, max_key);
        const std::vector<Record> full_s = use_skewed_workload
            ? generate_relation_skewed(NS, seed ^ kRelationSSeedXor, max_key, p, hot_partitions, skew_percent)
            : generate_relation(NS, seed ^ kRelationSSeedXor, max_key);

        ProfilingTimers seq_timers{};
        const JoinResult seq_result = partitioned_hash_join_sequential(full_r, full_s, p, seq_timers);

        if (!same_join_result(seq_result, global_result)) {
            validation_ok = 0;
            std::cerr << "Validation failed: MPI result != sequential result\n";
            print_join_result(std::cerr, "MPI", global_result);
            print_join_result(std::cerr, "Seq", seq_result);
        }

        if (validation_ok && NR <= 500 && NS <= 500) {
            const JoinResult naive = naive_join_verifier(full_r, full_s);
            if (!same_join_result(seq_result, naive)) {
                validation_ok = 0;
                std::cerr << "Validation failed: sequential partitioned join != naive join\n";
                print_join_result(std::cerr, "Seq  ", seq_result);
                print_join_result(std::cerr, "Naive", naive);
            }
        }
    }

    MPI_Bcast(&validation_ok, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        print_mpi_report(global_result, global_timers, NR, NS, seed, max_key, p,
                         workload, hot_partitions, skew_percent, world_size);
        if (verify) {
            std::cout << (validation_ok ? "Validation MPI VS Sequential = OK\n"
                                       : "Validation MPI VS Sequential = FAILED\n");
        } else {
            std::cout << "Validation skipped (use -verify flag to enable)\n";
        }
    }

    return finalize_with_code(validation_ok ? 0 : 2);
}
