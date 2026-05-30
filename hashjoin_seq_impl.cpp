#include "hashjoin.hpp"
#include <chrono>

JoinResult partitioned_hash_join_sequential(const std::vector<Record>& R,
                                                   const std::vector<Record>& S,
                                                   std::uint32_t p,
                                                   ProfilingTimers& timers) { 
    // Phase 1: partition both relations
    const PartitionedRelation Rpart = partition_relation(R, p, timers);
    const PartitionedRelation Spart = partition_relation(S, p, timers);

    // Phase 2 + 3: local joins and global reduction
    JoinResult total{};


    // Timing the Local Joins
    auto t0 = std::chrono::steady_clock::now();
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        const JoinResult local = join_one_partition(Rpart, Spart, pid);
        total.join_count += local.join_count;
        total.checksum1 += local.checksum1;
        total.checksum2 += local.checksum2;
    }
    auto t1 = std::chrono::steady_clock::now();
    timers.local_join += std::chrono::duration<double>(t1 - t0).count();

    return total;
}

