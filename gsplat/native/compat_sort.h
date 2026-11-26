#pragma once

#include <algorithm>
#include <cstdint>
#include <future>
#include <vector>

// Keep the same comparison-sort tie permutation as the CPU torch.sort path.
// Pair size and parallel execution do not change comparisons or swaps. Python
// verifies the installed torch runtime before using this optional implementation.
struct CompatTilePair { std::uint32_t tile, gaussian; };
struct CompatTileLess {
    bool operator()(const CompatTilePair& a, const CompatTilePair& b) const { return a.tile < b.tile; }
};

#if defined(_LIBCPP_VERSION) && _LIBCPP_VERSION == 210106
// Split only at libc++'s own partition boundaries. Sorting either disjoint
// child concurrently retains its unstable permutation, including equal keys.
inline void compat_sort_range(CompatTilePair* first, CompatTilePair* last,
                              std::ptrdiff_t depth, bool leftmost, unsigned workers) {
    CompatTileLess compare;
    using Policy = std::_ClassicAlgPolicy;
    using Compare = CompatTileLess&;
    if (workers < 2 || last-first < 65536 || !depth) {
        std::__introsort<Policy, Compare, CompatTilePair*, false>(first, last, compare, depth, leftmost);
        return;
    }
    const auto length = last-first, half = length/2;
    --depth;
    std::__sort3<Policy, Compare>(first, first+half, last-1, compare);
    std::__sort3<Policy, Compare>(first+1, first+half-1, last-2, compare);
    std::__sort3<Policy, Compare>(first+2, first+half+1, last-3, compare);
    std::__sort3<Policy, Compare>(first+half-1, first+half, first+half+1, compare);
    std::iter_swap(first, first+half);
    if (!leftmost && !compare(*(first-1), *first)) {
        first = std::__partition_with_equals_on_left<Policy, CompatTilePair*, Compare>(first, last, compare);
        compat_sort_range(first, last, depth, leftmost, workers);
        return;
    }
    const auto partition = std::__partition_with_equals_on_right<Policy, CompatTilePair*, Compare>(first, last, compare);
    auto pivot = partition.first;
    if (partition.second) {
        const bool left_sorted = std::__insertion_sort_incomplete<Policy, Compare>(first, pivot, compare);
        const bool right_sorted = std::__insertion_sort_incomplete<Policy, Compare>(pivot+1, last, compare);
        if (left_sorted && right_sorted) return;
        if (left_sorted) { compat_sort_range(pivot+1, last, depth, leftmost, workers); return; }
        if (right_sorted) { compat_sort_range(first, pivot, depth, leftmost, workers); return; }
    }
    auto left = std::async(std::launch::async, [=] {
        compat_sort_range(first, pivot, depth, leftmost, workers/2);
    });
    compat_sort_range(pivot+1, last, depth, false, workers-workers/2);
    left.get();
}
#endif

inline void compat_sort(std::vector<CompatTilePair>& pairs, unsigned workers) {
    if (pairs.size() < 2) return;
#if defined(_LIBCPP_VERSION) && _LIBCPP_VERSION == 210106
    const auto depth = 2 * (31-__builtin_clz(unsigned(pairs.size())));
    compat_sort_range(pairs.data(), pairs.data()+pairs.size(), depth, true,
                      std::max(1u, std::min(workers, 4u)));
#else
    // Other SDKs keep a sequential standard-library implementation. If its
    // tie order differs from torch, runtime verification selects torch instead.
    std::sort(pairs.begin(), pairs.end(), CompatTileLess{});
#endif
}
