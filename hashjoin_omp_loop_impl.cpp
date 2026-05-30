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

PartitionedRelation partition_relation_omp_loop(const std::vector<Record>& rel,
                                                std::uint32_t p,
                                                std::uint32_t num_threads,
                                                ProfilingTimers& timers) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);
    const auto ranges = split_range(rel.size(), T);

    // Phase 1: local histograms. Each OpenMP loop iteration owns one input range
    // and one private histogram, so no atomics or locks are needed in the hot loop.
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

    // Phase 2: prefix sum and per-range offsets. This is small compared with
    // histogram/scatter/join, so it stays sequential just like in Module 2.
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

    // Phase 3: scatter. Each loop iteration writes into the region reserved for
    // its range and partition, so writes are disjoint and no synchronization is needed.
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

JoinResult join_partitions_omp_loop(const PartitionedRelation& Rpart,
                                    const PartitionedRelation& Spart,
                                    std::uint32_t p,
                                    std::uint32_t num_threads) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);

    JoinResult total{};

#pragma omp parallel num_threads(T)
    {
        JoinResult local{};

#pragma omp for schedule(static)
        for (std::int64_t pid_i = 0; pid_i < static_cast<std::int64_t>(p); ++pid_i) {
            const std::uint32_t pid = static_cast<std::uint32_t>(pid_i);
            const JoinResult part = join_one_partition(Rpart, Spart, pid);
            local.join_count += part.join_count;
            local.checksum1 += part.checksum1;
            local.checksum2 += part.checksum2;
        }

#pragma omp critical
        {
            total.join_count += local.join_count;
            total.checksum1 += local.checksum1;
            total.checksum2 += local.checksum2;
        }
    }

    return total;
}

} // anonymous namespace

JoinResult partitioned_hash_join_omp_loop(const std::vector<Record>& R,
                                           const std::vector<Record>& S,
                                           std::uint32_t p,
                                           std::uint32_t num_threads,
                                           ProfilingTimers& timers) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);

    const PartitionedRelation Rpart = partition_relation_omp_loop(R, p, T, timers);
    const PartitionedRelation Spart = partition_relation_omp_loop(S, p, T, timers);

    auto t0 = std::chrono::steady_clock::now();
    const JoinResult total = join_partitions_omp_loop(Rpart, Spart, p, T);
    auto t1 = std::chrono::steady_clock::now();
    timers.local_join += std::chrono::duration<double>(t1 - t0).count();

    return total;
}
