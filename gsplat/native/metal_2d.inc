// Specializations of projection.inc and metal_raster.inc; see ../LICENSE.
// The 2D projections have zero depth. Preserve the existing (tile, Gaussian ID)
// order without carrying a redundant 64-bit depth key through every pass.
kernel void bin2d_count(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const int* radii [[buffer(2)]], device const int* cumulative [[buffer(3)]],
    constant Dimensions& bounds [[buffer(4)]], device const uint* metadata [[buffer(5)]],
    device atomic_uint* counts [[buffer(6)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0 || metadata[1]) return;
    uint2 first, end;
    get_tile_bbox(centers[g], radii[g], bounds, first, end);
    const int start = g ? cumulative[g-1] : 0;
    if (start < 0 || cumulative[g] > int(metadata[0]) ||
        cumulative[g]-start != int((end.x-first.x)*(end.y-first.y))) return;
    for (uint y = first.y; y < end.y; ++y)
        for (uint x = first.x; x < end.x; ++x)
            atomic_fetch_add_explicit(counts+y*bounds.x+x, 1u, memory_order_relaxed);
}

// One SIMD group scans the tile table in contiguous 32-element chunks.
kernel void bin2d_prefix(
    constant uint& tiles [[buffer(0)]], device const uint* counts [[buffer(1)]],
    device int2* bins [[buffer(2)]], device uint* cursors [[buffer(3)]],
    device int* overflow [[buffer(4)]], uint lane [[thread_index_in_simdgroup]]
) {
    uint offset = 0;
    bool dense = false;
    for (uint base = 0; base < tiles; base += 32) {
        const uint tile = base+lane;
        const uint count = tile < tiles ? counts[tile] : 0;
        const uint prefix = offset+simd_prefix_exclusive_sum(count);
        if (tile < tiles) {
            bins[tile] = count ? int2(prefix, prefix+count) : int2(0);
            cursors[tile] = prefix;
        }
        dense = dense || simd_any(count > 256);
        offset += simd_sum(count);
    }
    if (lane == 0) overflow[0] = int(dense);
}

kernel void bin2d_scatter(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const int* radii [[buffer(2)]], device const int* cumulative [[buffer(3)]],
    constant Dimensions& bounds [[buffer(4)]], device const uint* metadata [[buffer(5)]],
    device atomic_uint* cursors [[buffer(6)]], device int* ids [[buffer(7)]],
    device const int* overflow [[buffer(8)]], device long* raw_keys [[buffer(9)]],
    device int* raw_ids [[buffer(10)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0 || metadata[1]) return;
    uint2 first, end;
    get_tile_bbox(centers[g], radii[g], bounds, first, end);
    int raw = g ? cumulative[g-1] : 0;
    if (raw < 0 || cumulative[g] > int(metadata[0]) ||
        cumulative[g]-raw != int((end.x-first.x)*(end.y-first.y))) return;
    const bool fallback = overflow[0] != 0;
    for (uint y = first.y; y < end.y; ++y) {
        for (uint x = first.x; x < end.x; ++x) {
            const uint tile = y*bounds.x+x;
            const uint index = atomic_fetch_add_explicit(cursors+tile, 1u, memory_order_relaxed);
            ids[index] = int(g);
            // Dense tiles retain the old global sort's input order and choice
            // of the first 256 intersections, including its tie handling.
            if (fallback) { raw_keys[raw] = long(tile) << 32; raw_ids[raw] = int(g); }
            ++raw;
        }
    }
}

template <uint Registers, uint Width, uint Stride> struct IdSortStage {
    static inline void apply(thread uint (&values)[Registers], uint lane) {
        if (Stride < 32) {
#pragma unroll
            for (uint r = 0; r < Registers; ++r) {
                const uint other = simd_shuffle_xor(values[r], ushort(Stride));
                const bool ascending = ((lane+32*r)&Width) == 0;
                const bool lower = (lane&Stride) == 0;
                values[r] = lower == ascending ? min(values[r], other) : max(values[r], other);
            }
        } else {
#pragma unroll
            for (uint r = 0; r < Registers; ++r) {
                if ((r&(Stride/32)) == 0) {
                    const uint a = values[r], b = values[r^(Stride/32)];
                    const bool ascending = ((lane+32*r)&Width) == 0;
                    values[r] = ascending ? min(a, b) : max(a, b);
                    values[r^(Stride/32)] = ascending ? max(a, b) : min(a, b);
                }
            }
        }
        IdSortStage<Registers, Width, Stride/2>::apply(values, lane);
    }
};
template <uint Registers, uint Width> struct IdSortStage<Registers, Width, 0> {
    static inline void apply(thread uint (&)[Registers], uint) {}
};
template <uint Registers, uint Width> struct IdSortWidths {
    static inline void apply(thread uint (&values)[Registers], uint lane) {
        IdSortWidths<Registers, Width/2>::apply(values, lane);
        IdSortStage<Registers, Width, Width/2>::apply(values, lane);
    }
};
template <uint Registers> struct IdSortWidths<Registers, 1> {
    static inline void apply(thread uint (&)[Registers], uint) {}
};
template <uint Registers>
inline void sort_tile_ids(device int* ids, int start, uint count, uint lane) {
    uint values[Registers];
#pragma unroll
    for (uint r = 0; r < Registers; ++r)
        values[r] = lane+32*r < count ? uint(ids[start+lane+32*r]) : 0xffffffffu;
    IdSortWidths<Registers, Registers*32>::apply(values, lane);
#pragma unroll
    for (uint r = 0; r < Registers; ++r)
        if (lane+32*r < count) ids[start+lane+32*r] = int(values[r]);
}

// Four independent tile sorts per 128-thread group; all exchanges stay in
// SIMD registers, with no threadgroup scratch or threadgroup barriers.
kernel void bin2d_sort_tiles(
    constant uint& tiles [[buffer(0)]], device const int2* bins [[buffer(1)]],
    device int* ids [[buffer(2)]], device const int* overflow [[buffer(3)]],
    uint index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint tile = index/32;
    if (tile >= tiles || overflow[0]) return;
    const int2 range = bins[tile];
    const uint count = uint(range.y-range.x);
    if (count < 2 || count > 256) return;
    if (count <= 32) sort_tile_ids<1>(ids, range.x, count, lane);
    else if (count <= 64) sort_tile_ids<2>(ids, range.x, count, lane);
    else if (count <= 128) sort_tile_ids<4>(ids, range.x, count, lane);
    else sort_tile_ids<8>(ids, range.x, count, lane);
}

kernel void pack_splat_parameters(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const packed_float3* conics [[buffer(2)]], device const packed_float3* colors [[buffer(3)]],
    device const float* opacities [[buffer(4)]], device SplatParameters* output [[buffer(5)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= count) return;
    const float3 conic = conics[g];
    output[g].spatial = float4(centers[g], conic.xy);
    output[g].appearance = float4(conic.z, float3(colors[g]));
    output[g].opacity = opacities[g];
}

kernel void raster_sum_forward_packed(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device packed_float3* image [[buffer(11)]],
    device float* final_t [[buffer(12)]], device int* final_idx [[buffer(13)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float2 centers[256];
    threadgroup packed_float3 conics[256], colors[256];
    threadgroup float opacities[256];
    const int2 range = bins[tile];
    const uint count = uint(min(256, range.y-range.x));
    if (lane < count) {
        const int g = ids[range.x+lane];
        const float4 a = parameters[g].spatial, b = parameters[g].appearance;
        centers[lane] = a.xy; conics[lane] = packed_float3(a.zw, b.x);
        colors[lane] = packed_float3(b.yzw); opacities[lane] = parameters[g].opacity;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint x = (tile%p.tiles_x)*16+lane%16, y = (tile/p.tiles_x)*16+lane/16;
    if (x >= p.width || y >= p.height) return;
    float3 value = float3(0.f);
    int last = 0;
    for (uint i = 0; i < count; ++i) {
        const float2 delta = centers[i]-float2(x, y);
        const float sigma = spatial_sigma(conics[i], delta);
        if (sigma < 0.f || (opacities[i] >= 0.f && opacities[i] <= 1.f && sigma > 6.f)) continue;
        const float alpha = min(1.f, opacities[i]*exp(-sigma));
        if (sigma < 0.f || alpha < 1.f/255.f) continue;
        const float3 color = colors[i];
        value.x += color.x*alpha; value.y += color.y*alpha; value.z += color.z*alpha;
        last = range.x+i;
    }
    const uint pixel = y*p.width+x;
    image[pixel] = packed_float3(value); final_t[pixel] = 1.f; final_idx[pixel] = last;
}

kernel void raster_sum_backward_packed(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const float2* centers [[buffer(3)]],
    device const packed_float3* conics [[buffer(4)]], device const packed_float3* colors [[buffer(5)]],
    device const float* opacities [[buffer(6)]], device const int* final_idx [[buffer(12)]],
    device const packed_float3* grad_image [[buffer(13)]], device SplatGradient* partials [[buffer(23)]],
    device atomic_int* heads [[buffer(24)]], device int* next [[buffer(25)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup packed_float3 incoming[256];
    threadgroup int last[256];
    raster_sum_backward_partials_impl<SplatGradient, true>(p, ids, bins, centers, conics, colors,
        opacities, final_idx, grad_image, partials, heads, next, tile, tid, lane, simd, incoming, last, parameters);
}
