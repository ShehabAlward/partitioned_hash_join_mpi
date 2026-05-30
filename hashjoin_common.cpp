#include "hashjoin.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <unordered_map>


bool read_arg_u64(int argc, char** argv, const std::string& name, std::uint64_t& out) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (name == argv[i]) {
            out = std::strtoull(argv[i + 1], nullptr, 10);
            return true;
        }
    }
    return false;
}

bool read_arg_string(int argc, char** argv, const std::string& name, std::string& out) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (name == argv[i]) {
            out = argv[i + 1];
            return true;
        }
    }
    return false;
}

bool has_flag(int argc, char** argv, const std::string& name) {
    for (int i = 1; i < argc; ++i) {
        if (name == argv[i]) {
            return true;
        }
    }
    return false;
}


void usage(const char* prog) {
    std::cerr
        << "Usage:\n"
        << "  " << prog << " -nr NR -ns NS -seed SEED -max-key K -p P [-t T] [-workload uniform|skewed] [-verify] [-print-dist]\n\n"
        << "Parameters:\n"
        << "  -nr               Number of records in relation R\n"
        << "  -ns               Number of records in relation S\n"
        << "  -seed             Deterministic seed\n"
        << "  -max-key          Keys are generated in [0, max-key)\n"
        << "  -p                Number of partitions (power of two required in this reference code)\n"
        << "  -t                Number of threads for parallel versions (default: 1)\n"
        << "  -workload         uniform or skewed (default: uniform)\n"
        << "  -hot-partitions   Number of hot partitions for skewed workload (default: 16)\n"
        << "  -skew-percent     Percentage of records forced into hot partitions (default: 80)\n"
        << "  -verify           Run correctness verification checks\n"
        << "  -print-dist       Print partition distribution for R and S\n";
}

bool is_power_of_two(std::uint32_t x) {
    return x != 0 && (x & (x - 1U)) == 0;
}

std::uint64_t splitmix64_mix(std::uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return x;
}

std::uint64_t splitmix64(std::uint64_t x) {
    return splitmix64_mix(x + 0x9e3779b97f4a7c15ULL);
}

std::uint64_t splitmix64_next(std::uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    return splitmix64_mix(state);
}

// ------------------------------------------------------------
// Skewed workload generation
// ------------------------------------------------------------
std::uint64_t make_key_for_low_partition(std::uint32_t pid,
                                         std::uint64_t random_value,
                                         std::uint64_t max_key,
                                         std::uint32_t p) {
    const std::uint64_t upper = std::min<std::uint64_t>(max_key, 1ULL << 32);
    const std::uint64_t count = ((upper - 1ULL - pid) / p) + 1ULL;
    return static_cast<std::uint64_t>(pid) + (random_value % count) * static_cast<std::uint64_t>(p);
}

std::vector<Record> generate_relation(std::size_t n, std::uint64_t seed, std::uint64_t max_key) {
    std::vector<Record> out(n);
    std::uint64_t state = seed;

    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t value = splitmix64_next(state);
        out[i].key = (max_key == 0) ? 0ULL : (value % max_key);
    }
    return out;
}



// ------------------------------------------------------------
// for each record:
//     choose a random number from 0 to 99

//     if number < skew_percent:
//         generate a key that maps to one of the hot partitions
//     else:
//         generate a normal random key
// ------------------------------------------------------------
std::vector<Record> generate_relation_skewed(std::size_t n,
                                             std::uint64_t seed,
                                             std::uint64_t max_key,
                                             std::uint32_t p,
                                             std::uint32_t hot_partitions,
                                             std::uint32_t skew_percent) {
    std::vector<Record> out(n);
    std::uint64_t state = seed;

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

    for (std::size_t i = 0; i < n; ++i) {
        const bool choose_hot = (splitmix64_next(state) % 100U) < effective_skew;

        if (choose_hot) {
            const std::uint32_t hot_pid = static_cast<std::uint32_t>(splitmix64_next(state) % effective_hot);
            out[i].key = make_key_for_low_partition(hot_pid, splitmix64_next(state), max_key, p);
        } else {
            out[i].key = splitmix64_next(state) % max_key;
        }
    }

    return out;
}




// Using the mapping from Module 1, which mixes the bits of the key before applying the mask.
std::uint32_t compute_partition_id(std::uint64_t key, std::uint32_t p) {
    const std::uint64_t mask = static_cast<std::uint64_t>(p - 1U);
    return static_cast<std::uint32_t>((key ^ (key >> 32)) & mask);
}




// ------------------------------------------------------------
// Histogram
// ------------------------------------------------------------
//
// Count how many records go to each partition.
//
// hist[pid] = number of records whose key maps to pid
//
std::vector<std::size_t> compute_histogram(const std::vector<Record>& rel, std::uint32_t p) {
    std::vector<std::size_t> hist(p, 0);

    for (const auto& rec : rel) {
        const std::uint32_t pid = compute_partition_id(rec.key, p);
        ++hist[pid];
    }
    return hist;
}


// ------------------------------------------------------------
// Prefix sum (exclusive scan)
// ------------------------------------------------------------
//
// Given a histogram, compute the begin offsets of each partition.
//
// Example:
//   hist  = [0, 1, 2, 5]
//   begin = [0, 0, 1, 3]
//
// Then partition p occupies (begin[p], begin[p] + hist[p]).
//
std::vector<std::size_t> exclusive_prefix_sum(const std::vector<std::size_t>& hist) {
    std::vector<std::size_t> begin(hist.size(), 0);
    std::size_t running = 0;

    for (std::size_t p = 0; p < hist.size(); ++p) {
        begin[p] = running;
        running += hist[p];
    }
    return begin;
}



// ------------------------------------------------------------
// Scatter into a partitioned array
// ------------------------------------------------------------
//
// Reorder records so that all records belonging to the same partition become
// contiguous in memory.
//
// We use a write cursor per partition, initialized from the begin offsets.
//
std::vector<Record> scatter_partitioned(const std::vector<Record>& rel,
                                               std::uint32_t p,
                                               const std::vector<std::size_t>& begin) {
    std::vector<Record> out(rel.size());

    // Current write position for each partition.
    std::vector<std::size_t> next = begin;

    for (const auto& rec : rel) {
        const std::uint32_t pid = compute_partition_id(rec.key, p);
        out[next[pid]++] = rec;
    }

    return out;
}



// ------------------------------------------------------------
// Full partitioning pipeline for one relation
// ------------------------------------------------------------
//
// This groups together the steps:
//   histogram -> prefix sum -> scatter -> end offsets
//
// After this phase, all records belonging to the same partition
// are stored contiguously in memory, enabling independent processing.
//
PartitionedRelation partition_relation(const std::vector<Record>& rel, std::uint32_t p, ProfilingTimers& timers) {
    
    // Timing the Histogram
    auto t0 = std::chrono::steady_clock::now();
    const auto hist = compute_histogram(rel, p);
    auto t1 = std::chrono::steady_clock::now();
    timers.histogram += std::chrono::duration<double>(t1 - t0).count();

    
    // Timing the Prefix Sum
    t0 = std::chrono::steady_clock::now();
    const auto begin = exclusive_prefix_sum(hist);
    t1 = std::chrono::steady_clock::now();
    timers.prefix_sum += std::chrono::duration<double>(t1 - t0).count();


    // Timing the Scatter
    t0 = std::chrono::steady_clock::now();
    auto data = scatter_partitioned(rel, p, begin);
    t1 = std::chrono::steady_clock::now();
    timers.scatter += std::chrono::duration<double>(t1 - t0).count();



    std::vector<std::size_t> end(p, 0);
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        end[pid] = begin[pid] + hist[pid];
    }

    return PartitionedRelation{
        .data = std::move(data),
        .begin = begin,
        .end = end
    };
}

// ------------------------------------------------------------
// Local join on one partition
// ------------------------------------------------------------
//
// We process one partition p as follows:
//
//   Build:
//     Scan R_p and compute countR[key]
//
//   Probe:
//     Scan S_p
//     If key k is present in countR, then each occurrence in S_p matches
//     countR[k] occurrences in R_p.
//
// Duplicates are handled by counting occurrences in R.
// Each record in S contributes as many matches as the multiplicity
// of its key in the corresponding partition of R.
//
JoinResult join_one_partition(const PartitionedRelation& Rpart,
                                     const PartitionedRelation& Spart,
                                     std::uint32_t pid) {
    JoinResult result{};

    const std::size_t r_begin = Rpart.begin[pid];
    const std::size_t r_end = Rpart.end[pid];
    const std::size_t s_begin = Spart.begin[pid];
    const std::size_t s_end = Spart.end[pid];

    // Nothing to do if either partition is empty.
    if (r_begin == r_end || s_begin == s_end) {
        return result;
    }

    // Build phase:
    // count how many times each key appears in R_p.
	//
	// NOTE: Adopting std::unordered_map is an implementation choice
	// of the reference code, not a mandatory part of the algorithm itself.
	// Students may discuss its impact on performance and, if properly justified,
	// replace it with alternative structures in their analysis or optimized versions,
	// provided that the overall join logic remains unchanged
	//
    std::unordered_map<std::uint64_t, std::uint32_t> countR;
    countR.reserve((r_end - r_begin) * 2);

    for (std::size_t i = r_begin; i < r_end; ++i) {
        ++countR[Rpart.data[i].key];
    }

    // Probe phase:
    // for each key in S_p, if it exists in countR, add countR[key] matches.
    for (std::size_t i = s_begin; i < s_end; ++i) {
        const std::uint64_t key = Spart.data[i].key;
        const auto it = countR.find(key);
        if (it != countR.end()) {
            const std::uint64_t multiplicity = it->second;

            result.join_count += multiplicity;
			result.checksum1 += splitmix64(key) * multiplicity;
			result.checksum2 += splitmix64(key ^ 0x9e3779b97f4a7c15ULL) * multiplicity;
        }
    }

    return result;
}


// ------------------------------------------------------------
// Verifier for very small inputs
// ------------------------------------------------------------
//
// This is useful only for debugging and correctness testing on tiny
// datasets. It checks all pairs directly, so its complexity is O(|R|*|S|).
//
JoinResult naive_join_verifier(const std::vector<Record>& R,
                                      const std::vector<Record>& S) {
    JoinResult result{};

    for (const auto& r : R) {
        for (const auto& s : S) {
            if (r.key == s.key) {
                result.join_count += 1;
				result.checksum1 += splitmix64(r.key);
				result.checksum2 += splitmix64(r.key ^ 0x9e3779b97f4a7c15ULL);
            }
        }
    }
    return result;
}


// ------------------------------------------------------------
// Validation helpers
// ------------------------------------------------------------
namespace {

    bool same_join_result(const JoinResult& a, const JoinResult& b) {
        return a.join_count == b.join_count &&
            a.checksum1  == b.checksum1 &&
            a.checksum2  == b.checksum2;
    }

    void print_join_result(const std::string& name, const JoinResult& r) {
        std::cerr << name
                << " join_count=" << r.join_count
                << " checksum1=" << r.checksum1
                << " checksum2=" << r.checksum2
                << "\n";
    }

    bool validate_parallel_vs_sequential(const JoinResult& seq,
                                        const JoinResult& par) {
        if (!same_join_result(seq, par)) {
            std::cerr << "Validation failed: parallel != sequential\n";
            print_join_result("Seq", seq);
            print_join_result("Par", par);
            return false;
        }
        return true;
    }

    bool validate_against_naive(const std::vector<Record>& R,
                                const std::vector<Record>& S,
                                std::uint32_t P) {
        ProfilingTimers dummy_timers{};
        const JoinResult fast  = partitioned_hash_join_sequential(R, S, P, dummy_timers);
        const JoinResult naive = naive_join_verifier(R, S);

        if (!same_join_result(fast, naive)) {
            std::cerr << "Validation failed: sequential partitioned join != naive join\n";
            print_join_result("Fast ", fast);
            print_join_result("Naive", naive);
            return false;
        }
        return true;
    }

    bool validate_partition_pipeline(const std::vector<Record>& R,
                                    const std::vector<Record>& S,
                                    std::uint32_t P) {
        ProfilingTimers dummy_timers{};
        const auto histR = compute_histogram(R, P);
        const auto histS = compute_histogram(S, P);

        const auto Rpart = partition_relation(R, P, dummy_timers);
        const auto Spart = partition_relation(S, P, dummy_timers);

        for (std::uint32_t pid = 0; pid < P; ++pid) {
            const std::size_t r_size = Rpart.end[pid] - Rpart.begin[pid];
            const std::size_t s_size = Spart.end[pid] - Spart.begin[pid];

            if (r_size != histR[pid]) {
                std::cerr << "Validation failed: R partition size mismatch at pid=" << pid << "\n";
                return false;
            }
            if (s_size != histS[pid]) {
                std::cerr << "Validation failed: S partition size mismatch at pid=" << pid << "\n";
                return false;
            }
        }

        for (std::uint32_t pid = 0; pid < P; ++pid) {
            for (std::size_t i = Rpart.begin[pid]; i < Rpart.end[pid]; ++i) {
                if (compute_partition_id(Rpart.data[i].key, P) != pid) {
                    std::cerr << "Validation failed: misplaced key in R at pid=" << pid << "\n";
                    return false;
                }
            }
            for (std::size_t i = Spart.begin[pid]; i < Spart.end[pid]; ++i) {
                if (compute_partition_id(Spart.data[i].key, P) != pid) {
                    std::cerr << "Validation failed: misplaced key in S at pid=" << pid << "\n";
                    return false;
                }
            }
        }

        JoinResult sum_local{};
        for (std::uint32_t pid = 0; pid < P; ++pid) {
            const JoinResult local = join_one_partition(Rpart, Spart, pid);
            sum_local.join_count += local.join_count;
            sum_local.checksum1  += local.checksum1;
            sum_local.checksum2  += local.checksum2;
        }

        ProfilingTimers dummy_timers2{};
        const JoinResult total = partitioned_hash_join_sequential(R, S, P, dummy_timers2);

        if (!same_join_result(sum_local, total)) {
            std::cerr << "Validation failed: sum of local joins != total join\n";
            print_join_result("local-sum", sum_local);
            print_join_result("total    ", total);
            return false;
        }

        return true;
    }

} // anonymous namespace




// Function to analyze and print the distribution of partition sizes
void analyze_distribution(const std::vector<Record>& rel, std::uint32_t p) {
    // Count how many records land in each partition for the current mapping.
    std::vector<std::size_t> counts(p, 0);
    for (const auto& rec : rel) {
        const std::uint32_t pid = compute_partition_id(rec.key, p);
        ++counts[pid];
    }

    // Calculating Min, Max, and Average
    std::size_t min_size = counts[0];
    std::size_t max_size = counts[0];
    double sum = 0;

    for (std::uint32_t pid = 0; pid < p; ++pid) {
        if (counts[pid] < min_size) min_size = counts[pid];
        if (counts[pid] > max_size) max_size = counts[pid];
        sum += counts[pid];
    }
    
    const double average = sum / static_cast<double>(p);

    // Calculating Standard Deviation
    double variance_sum = 0;
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        const double diff = counts[pid] - average;
        variance_sum += (diff * diff);
    }
    const double std_dev = std::sqrt(variance_sum / static_cast<double>(p));

    // Printing the Report
    std::cout << "\n---- Partition Distribution Analysis (P = " << p << ") ----" << std::endl;
    std::cout << "Average Size    : " << static_cast<std::size_t>(average) << " elements" << std::endl;
    std::cout << "Minimum Size    : " << min_size << " elements" << std::endl;
    std::cout << "Maximum Size    : " << max_size << " elements" << std::endl;
    
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Standard Deviation   : " << std_dev << std::endl;
    
}


int run_hashjoin_main(int argc, char** argv, const std::string& mode) {
    const bool use_parallel = (mode == "C++ threads");
    const bool use_omp_loop = (mode == "OpenMP loop");
    const bool use_omp_task = (mode == "OpenMP task");
    std::uint64_t nr = 0, ns = 0, seed = 0, max_key = 0, p = 0, t = 1;
    std::uint64_t hot_partitions_arg = 16;
    std::uint64_t skew_percent_arg = 80;
    std::string workload = "uniform";

    if (!read_arg_u64(argc, argv, "-nr", nr) ||
        !read_arg_u64(argc, argv, "-ns", ns) ||
        !read_arg_u64(argc, argv, "-seed", seed) ||
        !read_arg_u64(argc, argv, "-max-key", max_key) ||
        !read_arg_u64(argc, argv, "-p", p)) {
        usage(argv[0]);
        return 1;
    }

    if (read_arg_u64(argc, argv, "-t", t) && t == 0) {
        std::cerr << "Error: thread count must be at least 1.\n";
        return 1;
    }

    read_arg_string(argc, argv, "-workload", workload);
    read_arg_u64(argc, argv, "-hot-partitions", hot_partitions_arg);
    read_arg_u64(argc, argv, "-skew-percent", skew_percent_arg);

    if (workload != "uniform" && workload != "skewed") {
        std::cerr << "Error: workload must be either 'uniform' or 'skewed'.\n";
        return 1;
    }

    if (hot_partitions_arg == 0) {
        std::cerr << "Error: -hot-partitions must be at least 1.\n";
        return 1;
    }

    if (hot_partitions_arg > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "Error: -hot-partitions is too large.\n";
        return 1;
    }

    if (skew_percent_arg > 100) {
        std::cerr << "Error: -skew-percent must be in [0, 100].\n";
        return 1;
    }

    if (p > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "Error: P too large.\n";
        return 1;
    }

    if (t > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "Error: thread count too large.\n";
        return 1;
    }

    const std::uint32_t P = static_cast<std::uint32_t>(p);
    const std::uint32_t T = static_cast<std::uint32_t>(t);
    const std::uint32_t hot_partitions = static_cast<std::uint32_t>(hot_partitions_arg);
    const std::uint32_t skew_percent = static_cast<std::uint32_t>(skew_percent_arg);
    const bool verify = has_flag(argc, argv, "-verify");
    const bool print_distribution = has_flag(argc, argv, "-print-dist");

    if (!is_power_of_two(P)) {
        std::cerr << "Error: in this reference implementation, P must be a power of two.\n";
        return 1;
    }

    const std::size_t NR = static_cast<std::size_t>(nr);
    const std::size_t NS = static_cast<std::size_t>(ns);


    // Deterministic generation. We use two different seeds so that R and S are not identical.
    const bool use_skewed_workload = (workload == "skewed");
    const auto R = use_skewed_workload
        ? generate_relation_skewed(NR, seed, max_key, P, hot_partitions, skew_percent)
        : generate_relation(NR, seed, max_key);
    const auto S = use_skewed_workload
        ? generate_relation_skewed(NS, seed ^ 0xdeadebdecdeedef1ULL, max_key, P, hot_partitions, skew_percent)
        : generate_relation(NS, seed ^ 0xdeadebdecdeedef1ULL, max_key);

    // Struct for timing
    ProfilingTimers timers;

    // Time only the join pipeline, not input generation.
    const auto t0 = std::chrono::steady_clock::now();
    JoinResult result{};
    if (use_parallel) {
        result = partitioned_hash_join_parallel(R, S, P, T, timers);
    } else if (use_omp_loop) {
#ifdef HASHJOIN_HAS_OPENMP_LOOP
        result = partitioned_hash_join_omp_loop(R, S, P, T, timers);
#else
        std::cerr << "Error: this binary was not built with the OpenMP loop implementation.\n";
        return 1;
#endif
    } else if (use_omp_task) {
#ifdef HASHJOIN_HAS_OPENMP_TASK
        result = partitioned_hash_join_omp_task(R, S, P, T, timers);
#else
        std::cerr << "Error: this binary was not built with the OpenMP task implementation.\n";
        return 1;
#endif
    } else {
        result = partitioned_hash_join_sequential(R, S, P, timers);
    }

    const auto t1 = std::chrono::steady_clock::now();

    const double sec = std::chrono::duration<double>(t1 - t0).count();

    constexpr int label_width = 18;
    const auto print_line = [&](const char* label, const auto& value) {
        std::cout << "  " << std::left << std::setw(label_width) << label
                  << ": " << value << "\n";
    };
    const auto print_seconds = [&](const char* label, double value) {
        std::cout << "  " << std::left << std::setw(label_width) << label
                  << ": " << std::fixed << std::setprecision(6) << value << " s\n";
    };

    std::cout << "\n=== Hash Join Report ===\n";
    print_line("Mode", mode);
    print_line("Relation R", NR);
    print_line("Relation S", NS);
    print_line("Partitions", P);
    print_line("Threads", T);
    print_line("Seed", seed);
    print_line("Key range", std::string("[0, ") + std::to_string(max_key) + ")");
    print_line("Workload", workload);
    if (use_skewed_workload) {
        print_line("Hot partitions", hot_partitions);
        print_line("Skew percent", std::to_string(skew_percent) + "%");
    }

    std::cout << "\nResults\n";
    print_line("Join count", result.join_count);
    print_line("Checksum 1", result.checksum1);
    print_line("Checksum 2", result.checksum2);
    print_seconds("Total time", sec);

    std::cout << "\nProfiling\n";
    print_seconds("Histogram", timers.histogram);
    print_seconds("Prefix sum", timers.prefix_sum);
    print_seconds("Scatter", timers.scatter);
    print_seconds("Local join", timers.local_join);

    if (print_distribution) {
        std::cout << "\n========================================================================================================\n" << std::endl;
        std::cout << "\n---------------------R--------------------" << std::endl;
        analyze_distribution(R, P);
        std::cout << "\n---------------------S--------------------" << std::endl;
        analyze_distribution(S, P);
        std::cout << "\n========================================================================================================\n" << std::endl;
    }
    
    bool validation_ok = true;
    const bool is_parallel_implementation = use_parallel || use_omp_loop || use_omp_task;
    const bool is_sequential_mode = !is_parallel_implementation;

    if (verify) {
        // Strong validation for small sequential runs.
        if (NR <= 500 && NS <= 500 && is_sequential_mode) {
            validation_ok = validate_partition_pipeline(R, S, P) &&
                            validate_against_naive(R, S, P);

            if (!validation_ok) {
                std::cerr << "Validation Small = FAILED\n";
                return 2;
            }

            std::cout << "Validation Small = OK\n";
        }

        // Main validation for all parallel implementations.
        if (is_parallel_implementation) {
            ProfilingTimers seq_validation_timers{};
            const JoinResult seq_result =
                partitioned_hash_join_sequential(R, S, P, seq_validation_timers);

            validation_ok = validate_parallel_vs_sequential(seq_result, result);

            if (!validation_ok) {
                std::cerr << "Validation Implementation VS Sequential = FAILED\n";
                return 2;
            }

            std::cout << "Validation Implementation VS Sequential = OK\n";
        }
    } else {
        std::cout << "Validation skipped (use -verify flag to enable)\n";
    }

    return 0;

}
