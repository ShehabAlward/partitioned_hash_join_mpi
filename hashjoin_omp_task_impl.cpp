#include "hashjoin.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <omp.h>
#include <vector>

namespace {

struct IndexRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

std::vector<IndexRange> split_range(std::size_t n, std::uint32_t num_threads) {
    const std::uint32_t t = std::max<std::uint32_t>(1, num_threads);
    std::vector<IndexRange> ranges(t);

    const std::size_t base = n / t;
    const std::size_t rem = n % t;
    std::size_t cur = 0;

    for (std::uint32_t tid = 0; tid < t; ++tid) {
        const std::size_t len = base + (tid < rem ? 1 : 0);
        ranges[tid] = {cur, cur + len};
        cur += len;
    }
    return ranges;
}

// Same OpenMP loop-based partitioning strategy as hashjoin_omp_loop_impl.cpp.
// The task implementation focuses on the local-join phase, where skewed
// partitions create the most visible load imbalance.
PartitionedRelation partition_relation_omp_task(const std::vector<Record>& rel,
                                                std::uint32_t p,
                                                std::uint32_t num_threads,
                                                ProfilingTimers& timers) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);
    const auto ranges = split_range(rel.size(), T);

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<std::size_t>> local_hists(T, std::vector<std::size_t>(p, 0));

#pragma omp parallel for num_threads(T) schedule(static)
    for (std::int64_t tid_i = 0; tid_i < static_cast<std::int64_t>(T); ++tid_i) {
        const std::uint32_t tid = static_cast<std::uint32_t>(tid_i);
        auto& hist = local_hists[tid];
        for (std::size_t i = ranges[tid].begin; i < ranges[tid].end; ++i) {
            const std::uint32_t pid = compute_partition_id(rel[i].key, p);
            ++hist[pid];
        }
    }

    std::vector<std::size_t> hist(p, 0);
#pragma omp parallel for num_threads(T) schedule(static)
    for (std::int64_t pid_i = 0; pid_i < static_cast<std::int64_t>(p); ++pid_i) {
        const std::uint32_t pid = static_cast<std::uint32_t>(pid_i);
        std::size_t sum = 0;
        for (std::uint32_t tid = 0; tid < T; ++tid) {
            sum += local_hists[tid][pid];
        }
        hist[pid] = sum;
    }

    auto t1 = std::chrono::steady_clock::now();
    timers.histogram += std::chrono::duration<double>(t1 - t0).count();

    t0 = std::chrono::steady_clock::now();
    const auto begin = exclusive_prefix_sum(hist);

    std::vector<std::vector<std::size_t>> thread_offsets(T, std::vector<std::size_t>(p, 0));
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        std::size_t cursor = begin[pid];
        for (std::uint32_t tid = 0; tid < T; ++tid) {
            thread_offsets[tid][pid] = cursor;
            cursor += local_hists[tid][pid];
        }
    }
    t1 = std::chrono::steady_clock::now();
    timers.prefix_sum += std::chrono::duration<double>(t1 - t0).count();

    t0 = std::chrono::steady_clock::now();
    std::vector<Record> data(rel.size());

#pragma omp parallel for num_threads(T) schedule(static)
    for (std::int64_t tid_i = 0; tid_i < static_cast<std::int64_t>(T); ++tid_i) {
        const std::uint32_t tid = static_cast<std::uint32_t>(tid_i);
        auto next = thread_offsets[tid];
        for (std::size_t i = ranges[tid].begin; i < ranges[tid].end; ++i) {
            const Record rec = rel[i];
            const std::uint32_t pid = compute_partition_id(rec.key, p);
            data[next[pid]++] = rec;
        }
    }

    t1 = std::chrono::steady_clock::now();
    timers.scatter += std::chrono::duration<double>(t1 - t0).count();

    std::vector<std::size_t> end(p, 0);
#pragma omp parallel for num_threads(T) schedule(static)
    for (std::int64_t pid_i = 0; pid_i < static_cast<std::int64_t>(p); ++pid_i) {
        const std::uint32_t pid = static_cast<std::uint32_t>(pid_i);
        end[pid] = begin[pid] + hist[pid];
    }

    return PartitionedRelation{std::move(data), begin, end};
}

JoinResult join_partitions_omp_task(const PartitionedRelation& Rpart,
                                    const PartitionedRelation& Spart,
                                    std::uint32_t p,
                                    std::uint32_t num_threads) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);

    // One output slot per partition gives deterministic reduction and avoids
    // critical sections in the hot task body. Each task writes exactly one slot.
    std::vector<JoinResult> partial(p);

#pragma omp parallel num_threads(T)
    {
#pragma omp single nowait
        {
            for (std::uint32_t pid = 0; pid < p; ++pid) {
                const std::size_t r_size = Rpart.end[pid] - Rpart.begin[pid];
                const std::size_t s_size = Spart.end[pid] - Spart.begin[pid];

                // Empty partitions are cheap and do not need a task.
                if (r_size == 0 || s_size == 0) {
                    partial[pid] = JoinResult{};
                    continue;
                }

#pragma omp task firstprivate(pid) shared(partial, Rpart, Spart)
                {
                    partial[pid] = join_one_partition(Rpart, Spart, pid);
                }
            }
#pragma omp taskwait
        }
    }

    JoinResult total{};
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        total.join_count += partial[pid].join_count;
        total.checksum1 += partial[pid].checksum1;
        total.checksum2 += partial[pid].checksum2;
    }

    return total;
}

} // anonymous namespace

JoinResult partitioned_hash_join_omp_task(const std::vector<Record>& R,
                                          const std::vector<Record>& S,
                                          std::uint32_t p,
                                          std::uint32_t num_threads,
                                          ProfilingTimers& timers) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);

    const PartitionedRelation Rpart = partition_relation_omp_task(R, p, T, timers);
    const PartitionedRelation Spart = partition_relation_omp_task(S, p, T, timers);

    auto t0 = std::chrono::steady_clock::now();
    const JoinResult total = join_partitions_omp_task(Rpart, Spart, p, T);
    auto t1 = std::chrono::steady_clock::now();
    timers.local_join += std::chrono::duration<double>(t1 - t0).count();

    return total;
}
