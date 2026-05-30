
#include "hashjoin.hpp"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_map>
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

    // n = 10,
    // t = 3
    // base = 10\3 = 3
    // rem =  10 % 3 = 1

    // tid = 0: len = 3 + (0 < 1 ? 1 : 0) = 4, range = [0, 4), cur = 4
    // tid = 1: len = 3 + (1 < 1 ? 1 : 0) = 3, range = [4, 7), cur = 7
    // tid = 2: len = 3 + (2 < 1 ? 1 : 0) = 3, range = [7, 10), cur = 10

    for (std::uint32_t tid = 0; tid < t; ++tid) {
        const std::size_t len = base + (tid < rem ? 1 : 0);
        ranges[tid] = {cur, cur + len};
        cur += len;
    }
    return ranges;
}

PartitionedRelation partition_relation_parallel(const std::vector<Record>& rel,
                                                std::uint32_t p,
                                                std::uint32_t num_threads,
                                                ProfilingTimers& timers) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);
    const auto ranges = split_range(rel.size(), T);

    // Phase 1: thread-local histograms + reduction.
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::vector<std::size_t>> local_hists(T, std::vector<std::size_t>(p, 0));
    {
        std::vector<std::thread> workers;
        workers.reserve(T);
        for (std::uint32_t tid = 0; tid < T; ++tid) {
            workers.emplace_back([&, tid]() {
                auto& hist = local_hists[tid];
                for (std::size_t i = ranges[tid].begin; i < ranges[tid].end; ++i) {
                    const std::uint32_t pid = compute_partition_id(rel[i].key, p);
                    ++hist[pid];
                }
            });
        }
        for (auto& th : workers) {
            th.join();
        }
    }

    // Reduction of local histograms into the global histogram.
    std::vector<std::size_t> hist(p, 0);
    for (std::uint32_t tid = 0; tid < T; ++tid) {
        for (std::uint32_t pid = 0; pid < p; ++pid) {
            hist[pid] += local_hists[tid][pid];
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    timers.histogram += std::chrono::duration<double>(t1 - t0).count();

    // Phase 2: global prefix sum + per-thread offsets inside each partition.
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

    // Phase 3: parallel scatter using the reserved per-thread partition ranges.
    t0 = std::chrono::steady_clock::now();
    std::vector<Record> data(rel.size());
    {
        std::vector<std::thread> workers;
        workers.reserve(T);
        for (std::uint32_t tid = 0; tid < T; ++tid) {
            workers.emplace_back([&, tid]() {
                auto next = thread_offsets[tid];
                for (std::size_t i = ranges[tid].begin; i < ranges[tid].end; ++i) {
                    const Record rec = rel[i];
                    const std::uint32_t pid = compute_partition_id(rec.key, p);
                    data[next[pid]++] = rec;
                }
            });
        }
        for (auto& th : workers) {
            th.join();
        }
    }
    t1 = std::chrono::steady_clock::now();
    timers.scatter += std::chrono::duration<double>(t1 - t0).count();

    std::vector<std::size_t> end(p, 0);
    for (std::uint32_t pid = 0; pid < p; ++pid) {
        end[pid] = begin[pid] + hist[pid];
    }

    return PartitionedRelation{std::move(data), begin, end};
}

JoinResult join_partitions_parallel(const PartitionedRelation& Rpart,
                                    const PartitionedRelation& Spart,
                                    std::uint32_t p,
                                    std::uint32_t num_threads) {
    const std::uint32_t T = std::max<std::uint32_t>(1, std::min<std::uint32_t>(num_threads, p));
    const auto ranges = split_range(p, T);

    std::vector<JoinResult> partials(T);
    std::vector<std::thread> workers;
    workers.reserve(T);

    for (std::uint32_t tid = 0; tid < T; ++tid) {
        workers.emplace_back([&, tid]() {
            JoinResult local{};
            for (std::size_t pid = ranges[tid].begin; pid < ranges[tid].end; ++pid) {
                const JoinResult part = join_one_partition(Rpart, Spart, static_cast<std::uint32_t>(pid));
                local.join_count += part.join_count;
                local.checksum1 += part.checksum1;
                local.checksum2 += part.checksum2;
            }
            partials[tid] = local;
        });
    }

    for (auto& th : workers) {
        th.join();
    }

    JoinResult total{};
    for (const auto& local : partials) {
        total.join_count += local.join_count;
        total.checksum1 += local.checksum1;
        total.checksum2 += local.checksum2;
    }
    return total;
}

} // anonymous namespace

JoinResult partitioned_hash_join_parallel(const std::vector<Record>& r,
                                          const std::vector<Record>& s,
                                          std::uint32_t p,
                                          std::uint32_t num_threads,
                                          ProfilingTimers& timers) {
    const std::uint32_t T = std::max<std::uint32_t>(1, num_threads);

    const PartitionedRelation Rpart = partition_relation_parallel(r, p, T, timers);
    const PartitionedRelation Spart = partition_relation_parallel(s, p, T, timers);

    auto t0 = std::chrono::steady_clock::now();
    const JoinResult total = join_partitions_parallel(Rpart, Spart, p, T);
    auto t1 = std::chrono::steady_clock::now();
    timers.local_join += std::chrono::duration<double>(t1 - t0).count();

    return total;
}
