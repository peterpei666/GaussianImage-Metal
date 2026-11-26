// Specializations of projection.inc and metal_raster.inc; see ../LICENSE.
constant bool all_raster_splats [[function_constant(7)]];
constant bool elliptic_raster_bounds [[function_constant(8)]];
constant bool backward_subgroup16 [[function_constant(9)]];
constant bool raster_ballot_masks [[function_constant(12)]];
constant bool use_all_splats = is_function_constant_defined(all_raster_splats) && all_raster_splats;
constant bool use_ellipse_bounds = is_function_constant_defined(elliptic_raster_bounds) && elliptic_raster_bounds;
constant bool use_subgroup16 = is_function_constant_defined(backward_subgroup16) && backward_subgroup16;
constant bool use_ballot_masks = is_function_constant_defined(raster_ballot_masks) && raster_ballot_masks;
constant bool forward_small_tiles [[function_constant(13)]];
constant bool forward_quad_cull [[function_constant(14)]];
constant bool forward_exp2 [[function_constant(15)]];
constant bool use_small_tiles = is_function_constant_defined(forward_small_tiles) && forward_small_tiles;
constant bool use_quad_cull = is_function_constant_defined(forward_quad_cull) && forward_quad_cull;
constant bool use_exp2 = is_function_constant_defined(forward_exp2) && forward_exp2;
constant bool forward_tight_bins [[function_constant(16)]];
constant bool use_tight_bins = is_function_constant_defined(forward_tight_bins) && forward_tight_bins;
constant float raster_alpha_cutoff = 1.f/255.f;
constant float raster_sigma_limit = 6.f;
// The 2D projections have zero depth. Preserve the existing (tile, Gaussian ID)
// order without carrying a redundant 64-bit depth key through every pass.
kernel void bin2d_count(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const int* radii [[buffer(2)]], device const int* cumulative [[buffer(3)]],
    constant Dimensions& bounds [[buffer(4)]], device const uint* metadata [[buffer(5)]],
    device atomic_uint* counts [[buffer(6)]], constant uint& direct [[buffer(7)]],
    device const SplatParameters* parameters [[buffer(8)]], constant uint& tight [[buffer(9)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0 || (!direct && metadata[1])) return;
    uint2 first, end;
    get_tile_bbox(centers[g], radii[g], bounds, first, end);
    if (!direct) {
        const int start = g ? cumulative[g-1] : 0;
        if (start < 0 || cumulative[g] > int(metadata[0]) ||
            cumulative[g]-start != int((end.x-first.x)*(end.y-first.y))) return;
    }
    float2 center, extent;
    if (tight) {
        center = parameters[g].spatial.xy;
        extent = float2(parameters[g].extent_x, parameters[g].extent_y);
    }
    for (uint y = first.y; y < end.y; ++y)
        for (uint x = first.x; x < end.x; ++x) {
            if (tight) {
                const float2 local = center-float2(uint2(x,y)*16);
                if (any(((local < 0.f) & (abs(local) > extent)) |
                        ((local > 15.f) & (abs(local-15.f) > extent)))) continue;
            }
            atomic_fetch_add_explicit(counts+y*bounds.x+x, 1u, memory_order_relaxed);
        }
}

inline bool splat_misses_tile(float2 center, float2 extent, uint2 tile) {
    const float2 local = center-float2(tile*16);
    const bool2 below = (local < 0.f) & (abs(local) > extent);
    const bool2 above = (local > 15.f) & (abs(local-15.f) > extent);
    return any(below | above);
}

// The frozen renderer establishes this exact CPU tie permutation at setup.
// Check every current rectangle before indexing its saved destinations. A
// changed topology makes the batch fail; it cannot silently render stale IDs.
kernel void bin2d_compat_scatter(
    constant uint& count [[buffer(0)]], constant Dimensions& bounds [[buffer(1)]],
    device const float2* centers [[buffer(2)]], device const int* radii [[buffer(3)]],
    device const uint4* rects [[buffer(4)]], device const uint* offsets [[buffer(5)]],
    device const uint* targets [[buffer(6)]], device int* ids [[buffer(7)]],
    device const uint* metadata [[buffer(8)]], device atomic_uint* status [[buffer(9)]],
    constant uint& intersections [[buffer(10)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count || metadata[1]) return;
    uint2 first = uint2(0), end = uint2(0);
    if (radii[g] > 0) get_tile_bbox(centers[g], radii[g], bounds, first, end);
    if (metadata[0] != intersections || any(uint4(first, end) != rects[g])) {
        atomic_store_explicit(status, 1u, memory_order_relaxed);
        return;
    }
    const uint area = (end.x-first.x)*(end.y-first.y);
    for (uint i = 0; i < area; ++i) ids[targets[offsets[g]+i]] = int(g);
}

kernel void bin2d_scatter(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const int* radii [[buffer(2)]], device const int* cumulative [[buffer(3)]],
    constant Dimensions& bounds [[buffer(4)]], device const uint* metadata [[buffer(5)]],
    device atomic_uint* cursors [[buffer(6)]], device int* ids [[buffer(7)]], constant uint& direct [[buffer(8)]],
    device const SplatParameters* parameters [[buffer(9)]],
    device const int* overflow [[buffer(10)]], constant uint& prune [[buffer(11)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0 || metadata[1]) return;
    uint2 first, end;
    get_tile_bbox(centers[g], radii[g], bounds, first, end);
    if (!direct) {
        const int start = g ? cumulative[g-1] : 0;
        if (start < 0 || cumulative[g] > int(metadata[0]) ||
            cumulative[g]-start != int((end.x-first.x)*(end.y-first.y))) return;
    }
    const bool filter = prune && !overflow[0];
    float2 center, extent;
    if (filter) {
        center = parameters[g].spatial.xy;
        extent = float2(parameters[g].extent_x, parameters[g].extent_y);
    }
    for (uint y = first.y; y < end.y; ++y) {
        for (uint x = first.x; x < end.x; ++x) {
            if (filter && splat_misses_tile(center, extent, uint2(x,y))) continue;
            const uint tile = y*bounds.x+x;
            const uint index = atomic_fetch_add_explicit(cursors+tile, 1u, memory_order_relaxed);
            ids[index] = int(g);
        }
    }
}

// The tile histogram is also the total-intersection source for inference.
// Metadata status 4 defers rendering/updates until the exact CPU permutation
// is ready. Keep bins/counts for that continuation and zero discarded dispatches.
kernel void bin2d_prefix_metadata(
    constant uint& tiles [[buffer(0)]], device const uint* counts [[buffer(1)]],
    device int2* bins [[buffer(2)]], device uint* cursors [[buffer(3)]],
    constant uint& limit [[buffer(4)]], device int* overflow [[buffer(5)]],
    constant uint& capacity [[buffer(6)]], device uint* metadata [[buffer(7)]],
    constant uint& count [[buffer(8)]], uint lane [[thread_index_in_simdgroup]]
) {
    ulong offset = 0;
    bool dense = false;
    for (uint base = 0; base < tiles; base += 32) {
        const uint tile = base+lane;
        const uint hits = tile < tiles ? counts[tile] : 0;
        const ulong prefix = offset+ulong(simd_prefix_exclusive_sum(hits & 0xffffu))
            +(ulong(simd_prefix_exclusive_sum(hits >> 16)) << 16);
        if (tile < tiles) {
            bins[tile] = hits ? int2(prefix, prefix+hits) : int2(0);
            cursors[tile] = uint(prefix);
        }
        dense = dense || simd_any(hits > limit);
        offset += ulong(simd_sum(hits & 0xffffu))+(ulong(simd_sum(hits >> 16)) << 16);
    }
    if (lane == 0) {
        metadata[0] = uint(offset);
        metadata[1] = offset > 0x7ffffffful ? 3 : (offset > capacity ? 2 : (dense ? 4 : 0));
        const bool valid = metadata[1] == 0;
        metadata[2] = valid ? (count+31)/32 : 0;
        metadata[3] = metadata[4] = 1;
        metadata[5] = valid ? (uint(offset)+255)/256 : 0;
        metadata[6] = metadata[7] = 1;
        metadata[8] = valid ? tiles : 0;
        metadata[9] = metadata[10] = 1;
        overflow[0] = int(dense || !valid);
    }
}

// The host selects this variant when the total fits in a signed 32-bit index.
kernel void bin2d_prefix_parallel(
    constant uint& tiles [[buffer(0)]], device const uint* counts [[buffer(1)]],
    device int2* bins [[buffer(2)]], device uint* cursors [[buffer(3)]],
    constant uint& limit [[buffer(4)]], device int* overflow [[buffer(5)]],
    constant uint& capacity [[buffer(6)]], device uint* metadata [[buffer(7)]],
    constant uint& count [[buffer(8)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint totals[32], dense_flags[32];
    const uint chunk = (tiles+127)/128;
    const uint first = tid*chunk, end = min(tiles, first+chunk);
    uint total = 0;
    bool dense = false;
    for (uint i = first; i < end; ++i) {
        const uint hits = counts[i];
        total += hits;
        dense |= hits > limit;
    }
    uint prefix = simd_prefix_exclusive_sum(total);
    const uint subtotal = simd_sum(total);
    const bool group_dense = simd_any(dense);
    if (lane == 0) {
        totals[simd] = subtotal;
        dense_flags[simd] = group_dense;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        const uint wave_total = lane < 4 ? totals[lane] : 0;
        const uint wave_offset = simd_prefix_exclusive_sum(wave_total);
        const uint length = simd_sum(wave_total);
        const bool any_dense = simd_any(lane < 4 && dense_flags[lane]);
        if (lane < 4) totals[lane] = wave_offset;
        if (lane == 0) {
            const bool valid = length <= capacity && !any_dense;
            metadata[0] = length;
            metadata[1] = length > capacity ? 2 : (any_dense ? 4 : 0);
            metadata[2] = valid ? (count+31)/32 : 0;
            metadata[3] = metadata[4] = 1;
            metadata[5] = valid ? (length+255)/256 : 0;
            metadata[6] = metadata[7] = 1;
            metadata[8] = valid ? tiles : 0;
            metadata[9] = metadata[10] = 1;
            overflow[0] = int(any_dense || !valid);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    prefix += totals[simd];
    for (uint i = first; i < end; ++i) {
        const uint hits = counts[i];
        bins[i] = hits ? int2(prefix, prefix+hits) : int2(0);
        cursors[i] = prefix;
        prefix += hits;
    }
}

// Large images can exceed the conservative count*tiles int32 bound while
// their actual sparse intersection list still fits. Retain parallel scanning
// and detect overflow from actual counts. Split SIMD sums avoid 64-bit SIMD
// arithmetic; saturation is harmless once int32 capacity is already exceeded.
kernel void bin2d_prefix_parallel_wide(
    constant uint& tiles [[buffer(0)]], device const uint* counts [[buffer(1)]],
    device int2* bins [[buffer(2)]], device uint* cursors [[buffer(3)]],
    constant uint& limit [[buffer(4)]], device int* overflow [[buffer(5)]],
    constant uint& capacity [[buffer(6)]], device uint* metadata [[buffer(7)]],
    constant uint& count [[buffer(8)]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup ulong totals[4];
    threadgroup uint dense_flags[4], status;
    const uint chunk = (tiles+127)/128;
    const uint first = tid*chunk, end = min(tiles, first+chunk);
    ulong total = 0;
    bool dense = false;
    for (uint i = first; i < end; ++i) {
        const uint hits = counts[i];
        total += hits;
        dense |= hits > limit;
    }
    const uint capped = uint(min(total, ulong(0x80000000u)));
    const uint low = capped & 65535u, high = capped >> 16;
    ulong prefix = ulong(simd_prefix_exclusive_sum(low)) +
                   (ulong(simd_prefix_exclusive_sum(high)) << 16);
    const ulong subtotal = ulong(simd_sum(low)) + (ulong(simd_sum(high)) << 16);
    const bool group_dense = simd_any(dense);
    if (lane == 0) {
        totals[simd] = subtotal;
        dense_flags[simd] = group_dense;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong group_offset = 0;
    for (uint i = 0; i < simd; ++i) group_offset += totals[i];
    if (tid == 0) {
        const ulong length = totals[0]+totals[1]+totals[2]+totals[3];
        const bool any_dense = dense_flags[0] || dense_flags[1] || dense_flags[2] || dense_flags[3];
        status = length > 0x7fffffffu ? 3 : (length > capacity ? 2 : (any_dense ? 4 : 0));
        const bool valid = status == 0;
        metadata[0] = uint(min(length, ulong(0x80000000u)));
        metadata[1] = status;
        metadata[2] = valid ? (count+31)/32 : 0;
        metadata[3] = metadata[4] = 1;
        metadata[5] = valid ? (uint(length)+255)/256 : 0;
        metadata[6] = metadata[7] = 1;
        metadata[8] = valid ? tiles : 0;
        metadata[9] = metadata[10] = 1;
        overflow[0] = int(dense_flags[0] || dense_flags[1] || dense_flags[2] || dense_flags[3] || !valid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (status && status != 4) return;
    uint offset = uint(prefix+group_offset);
    for (uint i = first; i < end; ++i) {
        const uint hits = counts[i];
        bins[i] = hits ? int2(offset, offset+hits) : int2(0);
        cursors[i] = offset;
        offset += hits;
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
template <uint Registers, typename Id>
inline void sort_tile_ids(device Id* ids, int start, uint count, uint lane) {
    uint values[Registers];
#pragma unroll
    for (uint r = 0; r < Registers; ++r)
        values[r] = lane+32*r < count ? uint(ids[start+lane+32*r]) : 0xffffffffu;
    IdSortWidths<Registers, Registers*32>::apply(values, lane);
#pragma unroll
    for (uint r = 0; r < Registers; ++r)
        if (lane+32*r < count) ids[start+lane+32*r] = Id(values[r]);
}

constant bool unordered_tile_ids [[function_constant(6)]];

// Four independent tile sorts per 128-thread group; all exchanges stay in
// SIMD registers, with no threadgroup scratch or threadgroup barriers.
kernel void bin2d_sort_tiles(
    constant uint& tiles [[buffer(0)]], device int2* bins [[buffer(1)]],
    device int* ids [[buffer(2)]], device const int* overflow [[buffer(3)]],
    device const uint* cursors [[buffer(4)]], constant uint& prune [[buffer(5)]],
    uint index [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint tile = index/32;
    if (tile >= tiles || overflow[0]) return;
    int2 range = int2(0);
    if (lane == 0) {
        range = bins[tile];
        if (prune && range.y != range.x) {
            range.y = int(cursors[tile]);
            bins[tile] = range;
        }
    }
    range = simd_broadcast_first(range);
    const uint count = uint(range.y-range.x);
    if (count < 2 || count > 256) return;
    if (unordered_tile_ids) return;
    if (count <= 32) sort_tile_ids<1>(ids, range.x, count, lane);
    else if (count <= 64) sort_tile_ids<2>(ids, range.x, count, lane);
    else if (count <= 128) sort_tile_ids<4>(ids, range.x, count, lane);
    else sort_tile_ids<8>(ids, range.x, count, lane);
}

// One atomic reserves a raw and (when accepted) a filtered position. The
// host limits this path to 16-bit Gaussian counts; each Gaussian visits a tile once.
kernel void bin2d_append_fixed(
    constant uint& count [[buffer(0)]], device const int* radii [[buffer(1)]],
    constant Dimensions& bounds [[buffer(2)]], device const SplatParameters* parameters [[buffer(3)]],
    device atomic_uint* counts [[buffer(4)]], device ushort* ids [[buffer(5)]],
    constant uint& prune [[buffer(6)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0) return;
    const SplatParameters item = parameters[g];
    const float2 center = item.spatial.xy, extent = float2(item.extent_x, item.extent_y);
    uint2 first, end;
    get_tile_bbox(center, radii[g], bounds, first, end);
    for (uint y = first.y; y < end.y; ++y) {
        for (uint x = first.x; x < end.x; ++x) {
            const uint tile = y*bounds.x+x;
            const bool keep = !prune || !splat_misses_tile(center, extent, uint2(x,y));
            const uint index = atomic_fetch_add_explicit(counts+tile, keep ? 65537u : 1u, memory_order_relaxed) >> 16;
            if (keep && index < 256) ids[tile*256+index] = ushort(g);
        }
    }
}

kernel void bin2d_sort_fixed(
    constant uint& tiles [[buffer(0)]], device const uint* counts [[buffer(1)]],
    device ushort* ids [[buffer(2)]], device int2* bins [[buffer(3)]],
    device atomic_uint* metadata [[buffer(4)]], device atomic_int* overflow [[buffer(5)]],
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint tile = i/32;
    if (tile >= tiles) return;
    const uint packed = counts[tile];
    const uint raw = packed & 65535u, count = packed >> 16;
    const bool full = use_tight_bins && use_all_splats;
    const bool too_many = (full ? count : raw) > 256;
    const int start = int(tile*256);
    if (lane == 0) {
        if (raw) atomic_fetch_add_explicit(metadata, raw, memory_order_relaxed);
        if (too_many) {
            atomic_store_explicit(overflow, 1, memory_order_relaxed);
            atomic_store_explicit(metadata+1, 4u, memory_order_relaxed);
        }
        bins[tile] = !too_many && count ? int2(start, start+count) : int2(0);
    }
    if (too_many || count < 2) return;
    if (unordered_tile_ids) return;
    if (count <= 32) sort_tile_ids<1>(ids, start, count, lane);
    else if (count <= 64) sort_tile_ids<2>(ids, start, count, lane);
    else if (count <= 128) sort_tile_ids<4>(ids, start, count, lane);
    else sort_tile_ids<8>(ids, start, count, lane);
}

// Bounded 32-bit lists extend the four-dispatch inference path to large
// images/counts. Only accepted entries consume capacity; overflow is explicit.
kernel void bin2d_append_wide(
    constant uint& count [[buffer(0)]], device const int* radii [[buffer(1)]],
    constant Dimensions& bounds [[buffer(2)]], device const SplatParameters* parameters [[buffer(3)]],
    device atomic_uint* counts [[buffer(4)]], device uint* ids [[buffer(5)]],
    constant uint& prune [[buffer(6)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0) return;
    const SplatParameters item = parameters[g];
    const float2 center = item.spatial.xy, extent = float2(item.extent_x, item.extent_y);
    uint2 first, end;
    get_tile_bbox(center, radii[g], bounds, first, end);
    for (uint y = first.y; y < end.y; ++y) {
        for (uint x = first.x; x < end.x; ++x) {
            if (prune && splat_misses_tile(center, extent, uint2(x,y))) continue;
            const uint tile = y*bounds.x+x;
            const uint index = atomic_fetch_add_explicit(counts+tile, 1u, memory_order_relaxed);
            if (index < 256) ids[tile*256+index] = g;
        }
    }
}

kernel void bin2d_finish_wide(
    constant uint& tiles [[buffer(0)]], device const uint* counts [[buffer(1)]],
    device const uint* ids [[buffer(2)]], device int2* bins [[buffer(3)]],
    device atomic_uint* metadata [[buffer(4)]], device atomic_int* overflow [[buffer(5)]],
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint tile = i/32;
    if (tile >= tiles || lane) return;
    const uint count = counts[tile];
    if (count) atomic_fetch_add_explicit(metadata, count, memory_order_relaxed);
    if (count > 256) {
        atomic_store_explicit(overflow, 1, memory_order_relaxed);
        atomic_store_explicit(metadata+1, 4u, memory_order_relaxed);
    }
    bins[tile] = count && count <= 256 ? int2(tile*256, tile*256+count) : int2(0);
}

constant bool use_unit_opacity [[function_constant(0)]];
constant bool unit_opacity_raster = is_function_constant_defined(use_unit_opacity) && use_unit_opacity;

inline void pack_splat(uint g, float2 center, float3 conic, device const packed_float3* colors,
    device const float* opacities, device SplatParameters* output) {
    output[g].spatial = float4(center, conic.xy);
    output[g].appearance = float4(conic.z, float3(colors[g]));
    const float opacity = unit_opacity_raster ? 1.f : opacities[g];
    const bool bounded = opacity >= 0.f && opacity <= 1.f;
    output[g].opacity = opacity;
    // Gershgorin lower bound of the actual FP32 conic. The conditioning guard
    // and sigma margin (8 vs 6) make this a conservative zero-contribution box.
    const float off = abs(conic.y);
    const float lower = min(conic.x-off, conic.z-off);
    const float upper = max(conic.x, conic.z)+off;
    float bound = INFINITY;
    if (bounded && isfinite(upper) && lower > upper*0.001f)
        bound = ceil(sqrt(16.f/lower))+1.f;
    output[g].reserved = as_type<uint>(bound);
    // Project the sigma=6 ellipse onto the pixel axes. Reject poorly
    // conditioned and extreme conics before relying on the FP32 determinant.
    float2 extent = float2(bound);
    const float product = conic.x*conic.z, det = product - conic.y*conic.y;
    if (bounded && conic.x > 0.f && conic.z > 0.f &&
        product > 1.e-30f && product < 1.e30f && det > 0.001f*product) {
        extent = min(extent, sqrt(12.5f*(conic.zx/det)) + 0.25f);
    }
    if (use_ellipse_bounds && bounded && opacity >= raster_alpha_cutoff &&
        conic.x > 0.f && conic.z > 0.f && product > 1.e-30f && product < 1.e30f && det > 1.e-5f*product) {
        const float limit = 2.f*log(opacity/raster_alpha_cutoff)+0.04f;
        extent = min(extent, sqrt(limit*(conic.zx/det))+0.25f);
        bound = max(extent.x, extent.y)+1.f;
        output[g].reserved = as_type<uint>(bound);
    }
    output[g].extent_x = extent.x; output[g].extent_y = extent.y;
}

inline void pack_splat(uint g, device const float2* centers,
    device const packed_float3* conics, device const packed_float3* colors,
    device const float* opacities, device SplatParameters* output) {
    pack_splat(g, centers[g], conics[g], colors, opacities, output);
}

kernel void pack_splat_parameters(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const packed_float3* conics [[buffer(2)]], device const packed_float3* colors [[buffer(3)]],
    device const float* opacities [[buffer(4)]], device SplatParameters* output [[buffer(5)]],
    uint g [[thread_position_in_grid]]
) {
    if (g >= count) return;
    pack_splat(g, centers, conics, colors, opacities, output);
}

// Inference projects and packs each Gaussian once, without an intervening
// device-memory dispatch. The shared projection helper keeps FP32 operations.
kernel void project_pack_2d_forward(
    constant uint& count [[buffer(0)]], constant uint& kind [[buffer(1)]],
    constant Dimensions& dims [[buffer(2)]], constant Dimensions& bounds [[buffer(3)]],
    device const float2* means [[buffer(4)]], device const float* shape [[buffer(5)]],
    device const float* rotation [[buffer(6)]], device const packed_float3* colors [[buffer(7)]],
    device const float* opacity [[buffer(8)]], device float2* xy [[buffer(9)]],
    device float* depth [[buffer(10)]], device int* radii [[buffer(11)]],
    device packed_float3* conics [[buffer(12)]], device int* hits [[buffer(13)]],
    device SplatParameters* packed [[buffer(14)]], device atomic_uint* tile_counts [[buffer(15)]],
    device uint* metadata [[buffer(16)]], device int* overflow [[buffer(17)]],
    constant uint& fixed_tiles [[buffer(18)]], constant uint& keep_auxiliary [[buffer(19)]],
    uint g [[thread_position_in_grid]]
) {
    // Fixed append reads packed parameters and radii and computes its own tile
    // bounds. If it overflows, the host reruns projection with the full outputs.
    const bool write_auxiliary = fixed_tiles == 0 || keep_auxiliary;
    // Histogram initialization shares the projection dispatch. The following
    // dispatch barrier orders these stores before bin2d_count's atomic adds.
    if (g < bounds.x*bounds.y) atomic_store_explicit(tile_counts+g, 0u, memory_order_relaxed);
    if (fixed_tiles && g == 0) {
        metadata[0] = metadata[1] = 0;
        metadata[8] = fixed_tiles;
        metadata[9] = metadata[10] = 1;
        overflow[0] = 0;
    }
    if (g >= count) return;
    float3 conic;
    if (kind) {
        const float2 scale = float2(shape[2*g], shape[2*g+1]);
        conic = project_gaussians_2d_scale_rot_forward_impl(means[g], scale, rotation[g], dims, bounds,
            xy, depth, radii, conics, hits, g, write_auxiliary);
    } else {
        const float3 elements = float3(shape[3*g], shape[3*g+1], shape[3*g+2]);
        conic = project_gaussians_2d_forward_impl(means[g], elements, dims, bounds,
            xy, depth, radii, conics, hits, g, write_auxiliary);
    }
    pack_splat(g, xy[g], write_auxiliary ? float3(conics[g]) : conic, colors, opacity, packed);
}

kernel void gather_tile_parameters(
    device const uint* metadata [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const SplatParameters* parameters [[buffer(2)]],
    device SplatParameters* tiles [[buffer(3)]], uint i [[thread_position_in_grid]]
) {
    if (metadata[1] || i >= metadata[0]) return;
    tiles[i] = parameters[ids[i]];
}

kernel void raster_sum_backward_packed(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const float2* centers [[buffer(3)]],
    device const packed_float3* conics [[buffer(4)]], device const packed_float3* colors [[buffer(5)]],
    device const float* opacities [[buffer(6)]], device const int* final_idx [[buffer(12)]],
    device const packed_float3* grad_image [[buffer(13)]], device SplatGradient* partials [[buffer(23)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup packed_float3 incoming[256];
    threadgroup int last[256];
    raster_sum_backward_partials_impl<SplatGradient, true, 4>(p, ids, bins, centers, conics, colors,
        opacities, final_idx, grad_image, partials, nullptr, nullptr, tile, tid, lane, simd, incoming, last, parameters);
}

constant bool use_narrow_tile_ids [[function_constant(2)]];
constant bool narrow_tile_ids = is_function_constant_defined(use_narrow_tile_ids) && use_narrow_tile_ids;

template<uint Batch>
struct RasterTileScratchBase {
    float4 geometry[Batch], appearance[Batch];
    float opacity[Batch];
    uint column_masks[Batch/32][8], row_masks[Batch/32][8];
};
using RasterTileScratch = RasterTileScratchBase<64>;

// Each SIMD group builds axis coverage masks for 32 consecutive splats.
// A 2x2 pixel group walks its candidate bits in the original Gaussian order.
template<bool Cached = false, bool Build = false, bool FastExp = false, uint Batch = 64>
inline void raster_sum_tile(int2 range, uint2 origin, uint tid, uint lane, uint simd,
    device const int* ids, device const SplatParameters* parameters, threadgroup RasterTileScratchBase<Batch>& shared,
    thread float3 (&values)[4], thread int (&last)[4], uint tile = 0,
    device uint* masks = nullptr, device SplatParameters* cached_parameters = nullptr) {
    const int count = use_all_splats ? range.y-range.x : min(range.y-range.x, 256);
    const uint col = (tid&7)*2, row = (tid/8)*2;
    for (int base = 0; base < count; base += Batch) {
        const bool valid = tid < Batch && base+int(tid) < count;
        float2 center = float2(0.f), extent = float2(0.f);
        if (valid) {
            const uint index = range.x+base+tid;
            uint parameter_index = index;
            if (!Cached) {
                parameter_index = narrow_tile_ids
                    ? uint(reinterpret_cast<device const ushort*>(ids)[index]) : uint(ids[index]);
            }
            const SplatParameters item = parameters[parameter_index];
            if (Build) cached_parameters[index] = item;
            shared.geometry[tid] = item.spatial; shared.appearance[tid] = item.appearance;
            if (!unit_opacity_raster) shared.opacity[tid] = item.opacity;
            center = item.spatial.xy-float2(origin);
            extent = float2(item.extent_x, item.extent_y);
        }
        const bool direct = use_small_tiles && !Cached && count <= 8;
        if (!Cached && !direct && tid < Batch) {
            const uint bit = valid ? 1u << lane : 0u;
#pragma unroll
            for (uint pair = 0; pair < 8; ++pair) {
                const float2 distance = min(abs(center-float(2*pair)), abs(center-float(2*pair+1)));
                const uint xs = use_ballot_masks ? uint((simd_vote::vote_t)simd_ballot(valid && !(distance.x > extent.x))) : simd_or(distance.x > extent.x ? 0u : bit);
                const uint ys = use_ballot_masks ? uint((simd_vote::vote_t)simd_ballot(valid && !(distance.y > extent.y))) : simd_or(distance.y > extent.y ? 0u : bit);
                if (lane == 0) {
                    shared.column_masks[simd][pair] = xs;
                    shared.row_masks[simd][pair] = ys;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int group = 0; group < min(int(Batch/32), (count-base+31)/32); ++group) {
            const uint mask_index = tile*512+(base/64)*128+group*64+tid;
            uint mask;
            if (Cached) mask = masks[mask_index];
            else if (direct) mask = (1u << uint(count))-1u;
            else {
                const uint xs = shared.column_masks[group][col/2];
                const uint ys = shared.row_masks[group][row/2];
                mask = xs & ys;
            }
            uint accepted = 0;
            while (mask) {
                const uint j = group*32+ctz(mask);
                mask &= mask-1;
                const float4 a = shared.geometry[j], b = shared.appearance[j];
                const float op = unit_opacity_raster ? 1.f : shared.opacity[j];
                const float2 dx = a.xx - float2(float(origin.x+col), float(origin.x+col+1));
                const float2 dy = a.yy - float2(float(origin.y+row), float(origin.y+row+1));
                if (use_quad_cull && !Build && op >= 0.f && op <= 1.f &&
                    a.z > 0.f && b.x > 0.f && a.z*b.x-a.w*a.w > .001f*a.z*b.x) {
                    const float qx = (dx.x+dx.y)*.5f, qy = (dy.x+dy.y)*.5f;
                    const float xx = a.z*qx*qx, yy = b.x*qy*qy, xy = a.w*qx*qy;
                    const float lower = .5f*(xx+yy)+xy
                        -.5f*(abs(a.z*qx+a.w*qy)+abs(a.w*qx+b.x*qy));
                    if (lower > 6.f+.01f+.0001f*(abs(xx)+abs(yy)+abs(xy))) continue;
                }
                const float2 xx = (a.z*dx)*dx, yy = (b.x*dy)*dy, cross = a.w*dx;
#pragma unroll
                for (uint k = 0; k < 4; ++k) {
                    const float xy = cross[k&1]*dy[k/2];
                    const float sigma = 0.5f*(xx[k&1]+yy[k/2])+xy;
                    if (Build) {
                        // A wider sigma=6 bound and cancellation-scaled margin
                        // keep the cache conservative across shader variants.
                        const float magnitude = abs(xx[k&1])+abs(yy[k/2])+abs(xy);
                        if (!(op >= 0.f && op <= 1.f && sigma > 6.f+1.e-4f*(1.f+magnitude)))
                            accepted |= 1u << (j&31);
                        continue;
                    }
                    if (sigma < 0.f || (op >= 0.f && op <= 1.f && sigma > raster_sigma_limit)) continue;
                    float alpha;
                    if constexpr (FastExp) alpha = min(1.f, op*(use_exp2
                        ? fast::exp2(-sigma*1.4426950408889634f) : fast::exp(-sigma)));
                    else alpha = min(1.f, op*precise::exp(-sigma));
                    if (alpha < raster_alpha_cutoff) continue;
                    accepted |= 1u << (j&31);
                    values[k] += b.yzw*alpha;
                    last[k] = range.x+base+j;
                }
            }
            if (Build) masks[mask_index] = accepted;
        }
        if (base+int(Batch) < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint2 raster_quad_pixel(uint2 origin, uint tid, uint k) {
    return origin + uint2((tid&7)*2+(k&1), (tid/8)*2+k/2);
}

inline void store_raster_quad(constant RasterParams& p, int2 range, uint2 origin, uint tid,
    device const uint* metadata, device const packed_float3* background,
    device packed_float3* image, device int* final_idx, uint outputs,
    thread float3 (&values)[4], thread int (&last)[4]) {
    if (outputs == 5 && (p.width & 1) == 0) {
        const uint2 first = raster_quad_pixel(origin, tid, 0);
        if (first.x < p.width) {
            const bool use_background = range.x == range.y && !metadata[0];
            device float2* planes = reinterpret_cast<device float2*>(image);
            const uint stride = p.width*p.height/2;
#pragma unroll
            for (uint row = 0; row < 2; ++row) {
                const uint y = first.y+row;
                if (y >= p.height) continue;
                const uint index = (y*p.width+first.x)/2;
                const float3 left = use_background ? float3(background[0]) : values[2*row];
                const float3 right = use_background ? float3(background[0]) : values[2*row+1];
                const float3 a = select(clamp(left, 0.f, 1.f), left, isnan(left));
                const float3 b = select(clamp(right, 0.f, 1.f), right, isnan(right));
                planes[index] = float2(a.x, b.x);
                planes[stride+index] = float2(a.y, b.y);
                planes[2*stride+index] = float2(a.z, b.z);
            }
        }
        return;
    }
#pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const uint2 pixel = raster_quad_pixel(origin, tid, k);
        if (pixel.x < p.width && pixel.y < p.height) {
            const uint i = pixel.y*p.width+pixel.x;
            if (outputs & 1) {
                const float3 rgb = range.x == range.y && !metadata[0] ? float3(background[0]) : values[k];
                if (outputs & 4) {
                    device float* planes = reinterpret_cast<device float*>(image);
                    const uint stride = p.width*p.height;
                    const float3 clamped = select(clamp(rgb, 0.f, 1.f), rgb, isnan(rgb));
                    planes[i] = clamped.x; planes[stride+i] = clamped.y; planes[2*stride+i] = clamped.z;
                } else image[i] = packed_float3(rgb);
            }
            if (outputs & 2) final_idx[i] = last[k];
        }
    }
}

kernel void raster_sum_forward_batched(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    device int* final_idx [[buffer(13)]], constant uint& outputs [[buffer(14)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    store_raster_quad(p, range, origin, tid, metadata, background, image, final_idx, outputs, values, last);
}

constant bool fast_raster_exp [[function_constant(4)]];

kernel void raster_sum_forward_image(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    device int* final_idx [[buffer(13)]], constant uint& outputs [[buffer(14)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    if (fast_raster_exp)
        raster_sum_tile<false, false, true>(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    else
        raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    store_raster_quad(p, range, origin, tid, metadata, background, image, final_idx, outputs & ~2u, values, last);
}

kernel void raster_sum_forward_batch32(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    device int* final_idx [[buffer(13)]], constant uint& outputs [[buffer(14)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterTileScratchBase<32> shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    if (fast_raster_exp)
        raster_sum_tile<false, false, true>(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    else
        raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    store_raster_quad(p, range, origin, tid, metadata, background, image, final_idx, outputs & ~2u, values, last);
}

struct RasterCellScratch {
    float4 geometry[64], appearance[64];
    float opacity[64];
    uint columns[2][16], rows[2][16];
};

template<uint Pixels>
inline void raster_sum_cells(constant RasterParams& p, device const int* ids, device const int2* bins,
    device const uint* metadata, device const packed_float3* background, device packed_float3* image,
    uint outputs, device const SplatParameters* parameters, uint tile, uint tid, uint lane, uint simd,
    threadgroup RasterCellScratch& shared) {
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const uint col = tid%16, row = (tid/16)*Pixels;
    const int2 range = bins[tile];
    const int count = use_all_splats ? range.y-range.x : min(range.y-range.x, 256);
    float3 values[Pixels] = {};
    for (int base = 0; base < count; base += 64) {
        if (tid < 64) {
            const bool valid = base+int(tid) < count;
            float2 center = float2(0.f), extent = float2(0.f);
            if (valid) {
                const uint i = range.x+base+tid;
                const uint g = narrow_tile_ids ? uint(reinterpret_cast<device const ushort*>(ids)[i]) : uint(ids[i]);
                const SplatParameters item = parameters[g];
                shared.geometry[tid] = item.spatial; shared.appearance[tid] = item.appearance;
                if (!unit_opacity_raster) shared.opacity[tid] = item.opacity;
                center = item.spatial.xy-float2(origin);
                extent = float2(item.extent_x, item.extent_y);
            }
#pragma unroll
            for (uint i = 0; i < 16; ++i) {
                const uint mask = uint((simd_vote::vote_t)simd_ballot(valid && !(abs(center.x-float(i)) > extent.x)));
                if (lane == 0) shared.columns[simd][i] = mask;
            }
#pragma unroll
            for (uint i = 0; i < 16/Pixels; ++i) {
                const float distance = min(abs(center.y-float(i*Pixels)), abs(center.y-float(i*Pixels+Pixels-1)));
                const uint mask = uint((simd_vote::vote_t)simd_ballot(valid && !(distance > extent.y)));
                if (lane == 0) shared.rows[simd][i] = mask;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int group = 0; group < min(2, (count-base+31)/32); ++group) {
            uint mask = shared.columns[group][col] & shared.rows[group][row/Pixels];
            while (mask) {
                const uint j = group*32+ctz(mask); mask &= mask-1;
                const float4 a = shared.geometry[j], b = shared.appearance[j];
                const float op = unit_opacity_raster ? 1.f : shared.opacity[j];
                const float dx = a.x-float(origin.x+col), xx = (a.z*dx)*dx, cross = a.w*dx;
#pragma unroll
                for (uint k = 0; k < Pixels; ++k) {
                    const float dy = a.y-float(origin.y+row+k);
                    const float sigma = .5f*(xx+(b.x*dy)*dy)+cross*dy;
                    if (sigma < 0.f || (op >= 0.f && op <= 1.f && sigma > raster_sigma_limit)) continue;
                    const float alpha = min(1.f, op*(fast_raster_exp ? fast::exp(-sigma) : precise::exp(-sigma)));
                    if (alpha < raster_alpha_cutoff) continue;
                    values[k] += b.yzw*alpha;
                }
            }
        }
        if (base+64 < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint k = 0; k < Pixels; ++k) {
        const uint x = origin.x+col, y = origin.y+row+k;
        if (x < p.width && y < p.height) {
            const uint index = y*p.width+x;
            const float3 value = range.x == range.y && !metadata[0] ? float3(background[0]) : values[k];
            if (outputs & 4) {
                const float3 rgb = select(clamp(value, 0.f, 1.f), value, isnan(value));
                device float* planes = reinterpret_cast<device float*>(image);
                const uint stride = p.width*p.height;
                planes[index] = rgb.x; planes[stride+index] = rgb.y; planes[2*stride+index] = rgb.z;
            } else image[index] = packed_float3(value);
        }
    }
}

kernel void raster_sum_forward_pair(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    constant uint& outputs [[buffer(14)]], device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterCellScratch shared;
    raster_sum_cells<2>(p, ids, bins, metadata, background, image, outputs, parameters, tile, tid, lane, simd, shared);
}

kernel void raster_sum_forward_pixel(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    constant uint& outputs [[buffer(14)]], device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterCellScratch shared;
    raster_sum_cells<1>(p, ids, bins, metadata, background, image, outputs, parameters, tile, tid, lane, simd, shared);
}

kernel void raster_sum_forward_cached(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    device int* final_idx [[buffer(13)]], constant uint& outputs [[buffer(14)]],
    device const SplatParameters* parameters [[buffer(26)]], device uint* masks [[buffer(27)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    if (fast_raster_exp)
        raster_sum_tile<true, false, true>(range, origin, tid, lane, simd, ids, parameters, shared, values, last, tile, masks);
    else
        raster_sum_tile<true>(range, origin, tid, lane, simd, ids, parameters, shared, values, last, tile, masks);
    store_raster_quad(p, range, origin, tid, metadata, background, image, final_idx, outputs & ~2u, values, last);
}

kernel void raster_prepare_cache(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const SplatParameters* parameters [[buffer(3)]],
    device SplatParameters* packed [[buffer(4)]], device uint* masks [[buffer(5)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    float3 values[4] = {};
    int last[4] = {};
    raster_sum_tile<false, true>(bins[tile], origin, tid, lane, simd, ids, parameters,
        shared, values, last, tile, masks, packed);
}


constant bool omit_training_indices [[function_constant(3)]];

kernel void raster_sum_training_mse(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    device int* final_idx [[buffer(13)]], constant uint& outputs [[buffer(14)]],
    device const packed_float3* target [[buffer(15)]], device float* parts [[buffer(16)]],
    constant uint& clamp_mask [[buffer(17)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    if (fast_raster_exp)
        raster_sum_tile<false, false, true>(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    else
        raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    const bool omit_indices = is_function_constant_defined(omit_training_indices) && omit_training_indices;
    float squared = 0.f;
#pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const uint2 pixel = raster_quad_pixel(origin, tid, k);
        if (pixel.x < p.width && pixel.y < p.height) {
            const uint i = pixel.y*p.width+pixel.x;
            const float3 raw = range.x == range.y && !metadata[0] ? float3(background[0]) : values[k];
            squared += training_pixel_mse(raw, target[i], p.width*p.height, clamp_mask, image[i]);
            if (!omit_indices && (outputs & 2)) final_idx[i] = last[k];
        }
    }
    const float subtotal = simd_sum(squared);
    if (lane == 0) parts[2*tile+simd] = subtotal;
}

template <bool CheckX = true>
inline void gaussian_pixel_gradient(
    float dx, float dy, float cx_dx, float cy_dx, float dx_term, float3 conic, float3 color,
    float opacity, float2 extent, bool bounded, device const packed_float3* image,
    uint pixel, thread float2& xy, thread float3& dc, thread float3& rgb, thread float& dop,
    bool opacity_gradient
) {
    if ((CheckX && abs(dx) > extent.x) || abs(dy) > extent.y) return;
    const float cz_dy = conic.z*dy;
    const float sigma = 0.5f*(dx_term+cz_dy*dy)+cy_dx*dy;
    if (sigma < 0.f || (bounded && sigma > raster_sigma_limit)) return;
    const float vis = fast_raster_exp ? fast::exp(-sigma) : precise::exp(-sigma);
    const float alpha = min(1.f, opacity*vis);
    if (alpha < raster_alpha_cutoff) return;
    const float3 v = image[pixel];
    if (all(v == 0.f)) return;
    float va = color.x*v.x;
    va += color.y*v.y; va += color.z*v.z;
    const float vs = -opacity*vis*va;
    rgb += alpha*v;
    if (opacity_gradient) dop += vis*va;
    const float half_vs = 0.5f*vs;
    const float half_dx = half_vs*dx;
    dc += float3(half_dx*dx, half_dx*dy, (half_vs*dy)*dy);
    xy += float2(vs*(cx_dx+conic.y*dy), vs*(cy_dx+cz_dy));
}

constant bool sparse_training_backward [[function_constant(1)]];
constant bool relaxed_training_reduction [[function_constant(5)]];

// A SIMD group owns a Gaussian. Well-conditioned, non-dense supports use a
// compact conservative pixel rectangle. Sensitive or dense cases retain the
// original tile/pixel reduction tree and first-256 selection.
inline float raster_group_sum(float value) {
    if (!use_subgroup16) return simd_sum(value);
    for (ushort offset = 8; offset; offset >>= 1) value += simd_shuffle_xor(value, offset);
    return value;
}
inline bool raster_group_any(bool value) {
    if (!use_subgroup16) return simd_any(value);
    uint bits = uint(value);
    for (ushort offset = 8; offset; offset >>= 1) bits |= simd_shuffle_xor(bits, offset);
    return bits != 0;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void raster_sum_backward_gaussian(
    constant RasterParams& p [[buffer(0)]], constant uint& count [[buffer(1)]],
    device const SplatParameters* parameters [[buffer(2)]], device const int* radii [[buffer(3)]],
    device const int* cumulative [[buffer(4)]], device const int* ids [[buffer(5)]],
    device const int2* bins [[buffer(6)]], device const uint* metadata [[buffer(7)]],
    device const packed_float3* grad_image [[buffer(8)]], device float2* grad_xy [[buffer(9)]],
    device packed_float3* grad_conic [[buffer(10)]], device packed_float3* grad_color [[buffer(11)]],
    device float* grad_opacity [[buffer(12)]], constant uint& training_flags [[buffer(13)]],
    device const uint* work_order [[buffer(14)]], uint index [[thread_position_in_grid]],
    uint physical_lane [[thread_index_in_simdgroup]]
) {
    const uint group_width = use_subgroup16 ? 16 : 32;
    const uint lane = physical_lane & (group_width-1);
    const uint job = index/group_width;
    const bool sparse_training = is_function_constant_defined(sparse_training_backward) && sparse_training_backward;
    const bool opacity_gradient = !sparse_training && !(training_flags & 1);
    const bool may_be_dense = !use_all_splats && !sparse_training && !(training_flags & 2);
    if (job >= count) return;
    const uint g = sparse_training ? work_order[job] : job;
    float2 total_xy = float2(0.f);
    float3 total_conic = float3(0.f), total_color = float3(0.f);
    float total_opacity = 0.f;
    if (metadata[1] == 0 && radii[g] > 0) {
        const SplatParameters item = parameters[g];
        const float4 a = item.spatial, b = item.appearance;
        const float opacity = unit_opacity_raster ? 1.f : item.opacity;
        const float support = as_type<float>(item.reserved);
        const float2 extent = float2(item.extent_x, item.extent_y);
        const float3 conic = float3(a.zw, b.x), color = b.yzw;
        const bool bounded = opacity >= 0.f && opacity <= 1.f;
        const Dimensions bounds = {p.tiles_x, (p.height+15)/16, 1};
        uint2 first, end;
        get_tile_bbox(a.xy, radii[g], bounds, first, end);
        const float off = abs(conic.y);
        const float condition = relaxed_training_reduction ? 0.001f : 0.05f;
        bool compact = isfinite(support) && support < 4096.f &&
            (use_ellipse_bounds || min(conic.x-off, conic.z-off) > condition*(max(conic.x, conic.z)+off));
        if (compact && may_be_dense) {
            for (uint ty = first.y; ty < end.y; ++ty)
                for (uint tx = first.x; tx < end.x; ++tx) {
                    const int2 range = bins[ty*p.tiles_x+tx];
                    if (range.y-range.x > 256) compact = false;
                }
        }
        if (compact) {
            const int lo_x = max(int(first.x*16), max(0, int(floor(a.x-support))));
            const int lo_y = max(int(first.y*16), max(0, int(floor(a.y-support))));
            const int hi_x = min(int(p.width), min(int(end.x*16), int(ceil(a.x+extent.x))+1));
            const int hi_y = min(int(p.height), min(int(end.y*16), int(ceil(a.y+extent.y))+1));
            // Keep lane ownership and each lane's summation order.
            const int start_x = lo_x + (max(lo_x, int(floor(a.x-extent.x)))-lo_x)/16*16;
            const int row_step = use_subgroup16 ? 1 : 2;
            const int start_y = lo_y + (max(lo_y, int(floor(a.y-extent.y)))-lo_y)/row_step*row_step;
            for (int base = start_x; base < hi_x; base += 16) {
                const int x = base+int(lane&15);
                if (x >= hi_x) continue;
                const float dx = a.x-float(x);
                if (abs(dx) > extent.x) continue;
                const float cx_dx = conic.x*dx, cy_dx = conic.y*dx, dx_term = cx_dx*dx;
                int y = start_y+int(lane/16);
                uint pixel = uint(y)*p.width+uint(x);
                for (; y < hi_y; y += row_step, pixel += row_step*p.width)
                    gaussian_pixel_gradient<false>(dx, a.y-float(y), cx_dx, cy_dx, dx_term, conic, color, opacity,
                        extent, bounded, grad_image, pixel, total_xy, total_conic, total_color, total_opacity, opacity_gradient);
            }
            total_xy = float2(raster_group_sum(total_xy.x), raster_group_sum(total_xy.y));
            total_conic = float3(raster_group_sum(total_conic.x), raster_group_sum(total_conic.y), raster_group_sum(total_conic.z));
            total_color = float3(raster_group_sum(total_color.x), raster_group_sum(total_color.y), raster_group_sum(total_color.z));
            if (opacity_gradient) total_opacity = raster_group_sum(total_opacity);
        } else {
            for (uint ty = first.y; ty < end.y; ++ty) {
                for (uint tx = first.x; tx < end.x; ++tx) {
                    const uint tile = ty*p.tiles_x+tx;
                    const int2 range = bins[tile];
                    if (may_be_dense && range.y-range.x > 256) {
                        bool selected = false;
                        for (uint base = 0; base < 256; base += group_width)
                            selected = selected || raster_group_any(ids[range.x+base+lane] == int(g));
                        if (!selected) continue;
                    }
                    const uint x = tx*16+(lane&15), base_y = ty*16+lane/16;
                    const float dx = a.x-float(x), cx_dx = conic.x*dx, cy_dx = conic.y*dx;
                    float2 xy = float2(0.f);
                    float3 dc = float3(0.f), rgb = float3(0.f);
                    float dop = 0.f;
#pragma unroll
                    for (uint row = 0; row < (use_subgroup16 ? 16 : 8); ++row) {
                        const uint y = base_y+(use_subgroup16 ? 1 : 2)*row;
                        if (x >= p.width || y >= p.height) continue;
                        gaussian_pixel_gradient(dx, a.y-float(y), cx_dx, cy_dx, cx_dx*dx, conic, color, opacity,
                            extent, bounded, grad_image, y*p.width+x, xy, dc, rgb, dop, opacity_gradient);
                    }
                    xy = float2(raster_group_sum(xy.x), raster_group_sum(xy.y));
                    dc = float3(raster_group_sum(dc.x), raster_group_sum(dc.y), raster_group_sum(dc.z));
                    rgb = float3(raster_group_sum(rgb.x), raster_group_sum(rgb.y), raster_group_sum(rgb.z));
                    if (opacity_gradient) dop = raster_group_sum(dop);
                    if (lane == 0) { total_xy += xy; total_conic += dc; total_color += rgb; total_opacity += dop; }
                }
            }
        }
    }
    if (lane == 0) {
        grad_xy[g] = total_xy; grad_conic[g] = packed_float3(total_conic);
        grad_color[g] = packed_float3(total_color);
        if (opacity_gradient) grad_opacity[g] = total_opacity;
    }
}
