// Histogram and per-tile bitonic sorting avoid a global comparison sort.
kernel void bin_sort_histogram(
    constant uint& count [[buffer(0)]],
    device const long* keys [[buffer(1)]],
    device atomic_uint* counts [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) atomic_fetch_add_explicit(counts + uint(ulong(keys[i]) >> 32), 1u, memory_order_relaxed);
}

kernel void bin_sort_prefix(
    constant uint& tiles [[buffer(0)]],
    device const uint* counts [[buffer(1)]],
    device int2* bins [[buffer(2)]],
    device uint* cursors [[buffer(3)]],
    constant uint& limit [[buffer(4)]],
    device int* overflow [[buffer(5)]]
) {
    uint offset = 0;
    for (uint tile = 0; tile < tiles; ++tile) {
        const uint count = counts[tile];
        bins[tile] = count ? int2(offset, offset + count) : int2(0);
        cursors[tile] = offset;
        if (count > limit) *overflow = 1;
        offset += count;
    }
}

kernel void bin_sort_scatter(
    constant uint& count [[buffer(0)]],
    device const long* keys [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device atomic_uint* cursors [[buffer(3)]],
    device long* sorted_keys [[buffer(4)]],
    device int* sorted_ids [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= count) return;
    const long key = keys[i];
    const uint tile = uint(ulong(key) >> 32);
    const uint target = atomic_fetch_add_explicit(cursors + tile, 1u, memory_order_relaxed);
    sorted_keys[target] = key;
    sorted_ids[target] = ids[i];
}

kernel void bin_sort_tiles(
    device const int2* bins [[buffer(0)]],
    device long* keys [[buffer(1)]],
    device int* ids [[buffer(2)]],
    device atomic_int* overflow [[buffer(3)]],
    constant uint& limit [[buffer(4)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int2 range = bins[tile];
    const uint count = uint(range.y - range.x);
    if (count < 2 || count > limit) return;
    uint size = 2;
    while (size < count) size <<= 1;
    threadgroup long local_keys[1024];
    threadgroup int local_ids[1024];
    for (uint i = tid; i < size; i += 256) {
        local_keys[i] = i < count ? keys[range.x + i] : 0x7fffffffffffffffL;
        local_ids[i] = i < count ? ids[range.x + i] : 0x7fffffff;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint width = 2; width <= size; width <<= 1) {
        for (uint stride = width >> 1; stride; stride >>= 1) {
            for (uint i = tid; i < size; i += 256) {
                const uint other = i ^ stride;
                if (other <= i) continue;
                const long a = local_keys[i], b = local_keys[other];
                const int ga = local_ids[i], gb = local_ids[other];
                const bool greater = a > b || (a == b && ga > gb);
                const bool less = a < b || (a == b && ga < gb);
                const bool ascending = (i & width) == 0;
                if (ascending ? greater : less) {
                    local_keys[i] = b;
                    local_keys[other] = a;
                    local_ids[i] = gb;
                    local_ids[other] = ga;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < count; i += 256) {
        // Equal-depth ordering affects alpha compositing. Let the existing
        // global sort choose the same tie order when such a tile is present.
        if (limit == 1024 && i && local_keys[i] == local_keys[i - 1]) {
            atomic_store_explicit(overflow, 1, memory_order_relaxed);
        }
        keys[range.x + i] = local_keys[i];
        ids[range.x + i] = local_ids[i];
    }
}
