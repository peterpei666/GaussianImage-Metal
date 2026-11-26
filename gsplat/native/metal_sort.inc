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
    device int* overflow [[buffer(5)]], uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]
) {
    uint offset = 0;
    bool dense = false;
    for (uint base = 0; base < tiles; base += width) {
        const uint tile = base+lane;
        const uint count = tile < tiles ? counts[tile] : 0;
        const uint prefix = offset+simd_prefix_exclusive_sum(count);
        if (tile < tiles) {
            bins[tile] = count ? int2(prefix, prefix+count) : int2(0);
            cursors[tile] = prefix;
        }
        dense = dense || simd_any(count > limit);
        offset += simd_sum(count);
    }
    if (lane == 0) overflow[0] = int(dense);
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

// An isolated same-depth pair is interchangeable for alpha compositing
// only when no pixel in this tile accepts both splats. Reuse the raster's
// FP32 sigma and cutoff, including its strict comparison at the boundary.
inline bool overlap_in_tile(uint tile, uint tiles_x, int lhs, int rhs,
    device const float2* centers, device const packed_float3* conics, device const float* opacity) {
    const float2 origin = float2(tile % tiles_x * 16, tile / tiles_x * 16);
    const float2 a = centers[lhs], b = centers[rhs];
    const float3 qa = conics[lhs], qb = conics[rhs];
    const float opa = opacity[lhs], opb = opacity[rhs];
    for (uint i = 0; i < 256; ++i) {
        const float2 pixel = origin + float2(i & 15, i / 16);
        const float sa = spatial_sigma(qa, a-pixel);
        if (sa < 0.f || min(0.999f, opa*exp(-sa)) < 1.f/255.f) continue;
        const float sb = spatial_sigma(qb, b-pixel);
        if (!(sb < 0.f || min(0.999f, opb*exp(-sb)) < 1.f/255.f)) return true;
    }
    return false;
}

kernel void bin_sort_tiles(
    device const int2* bins [[buffer(0)]],
    device long* keys [[buffer(1)]],
    device int* ids [[buffer(2)]],
    device atomic_int* overflow [[buffer(3)]],
    constant uint& limit [[buffer(4)]], constant uint& check_visibility [[buffer(5)]],
    device const float2* centers [[buffer(6)]], device const packed_float3* conics [[buffer(7)]],
    device const float* opacity [[buffer(8)]], constant Dimensions& bounds [[buffer(9)]],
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
        // Preserve global tie order whenever it can affect a rendered pixel.
        if (limit == 1024 && i && local_keys[i] == local_keys[i - 1]) {
            const bool larger_tie = (i > 1 && local_keys[i-2] == local_keys[i]) ||
                                    (i+1 < count && local_keys[i+1] == local_keys[i]);
            if (!check_visibility || larger_tie ||
                overlap_in_tile(tile, bounds.x, local_ids[i-1], local_ids[i], centers, conics, opacity))
                atomic_store_explicit(overflow, 1, memory_order_relaxed);
        }
        keys[range.x + i] = local_keys[i];
        ids[range.x + i] = local_ids[i];
    }
}
