// Specializations of projection.inc and metal_raster.inc; see ../LICENSE.
// The 2D projections have zero depth. Preserve the existing (tile, Gaussian ID)
// order without carrying a redundant 64-bit depth key through every pass.
kernel void bin2d_count(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const int* radii [[buffer(2)]], device const int* cumulative [[buffer(3)]],
    constant Dimensions& bounds [[buffer(4)]], device const uint* metadata [[buffer(5)]],
    device atomic_uint* counts [[buffer(6)]], constant uint& direct [[buffer(7)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count || radii[g] <= 0 || (!direct && metadata[1])) return;
    uint2 first, end;
    get_tile_bbox(centers[g], radii[g], bounds, first, end);
    if (!direct) {
        const int start = g ? cumulative[g-1] : 0;
        if (start < 0 || cumulative[g] > int(metadata[0]) ||
            cumulative[g]-start != int((end.x-first.x)*(end.y-first.y))) return;
    }
    for (uint y = first.y; y < end.y; ++y)
        for (uint x = first.x; x < end.x; ++x)
            atomic_fetch_add_explicit(counts+y*bounds.x+x, 1u, memory_order_relaxed);
}

kernel void bin2d_scatter(
    constant uint& count [[buffer(0)]], device const float2* centers [[buffer(1)]],
    device const int* radii [[buffer(2)]], device const int* cumulative [[buffer(3)]],
    constant Dimensions& bounds [[buffer(4)]], device const uint* metadata [[buffer(5)]],
    device atomic_uint* cursors [[buffer(6)]], device int* ids [[buffer(7)]], constant uint& direct [[buffer(8)]],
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
    for (uint y = first.y; y < end.y; ++y) {
        for (uint x = first.x; x < end.x; ++x) {
            const uint tile = y*bounds.x+x;
            const uint index = atomic_fetch_add_explicit(cursors+tile, 1u, memory_order_relaxed);
            ids[index] = int(g);
        }
    }
}

// The tile histogram is also the total-intersection source for inference.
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
        metadata[1] = offset > 0x7ffffffful ? 3 : (offset > capacity ? 2 : 0);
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

inline void pack_splat(uint g, device const float2* centers,
    device const packed_float3* conics, device const packed_float3* colors,
    device const float* opacities, device SplatParameters* output) {
    const float3 conic = conics[g];
    output[g].spatial = float4(centers[g], conic.xy);
    output[g].appearance = float4(conic.z, float3(colors[g]));
    output[g].opacity = opacities[g];
    // Gershgorin lower bound of the actual FP32 conic. The conditioning guard
    // and sigma margin (8 vs 6) make this a conservative zero-contribution box.
    const float off = abs(conic.y);
    const float lower = min(conic.x-off, conic.z-off);
    const float upper = max(conic.x, conic.z)+off;
    float bound = INFINITY;
    if (opacities[g] >= 0.f && opacities[g] <= 1.f && isfinite(upper) && lower > upper*0.001f)
        bound = ceil(sqrt(16.f/lower))+1.f;
    output[g].reserved = as_type<uint>(bound);
    // Project the sigma=6 ellipse onto the pixel axes. Reject poorly
    // conditioned and extreme conics before relying on the FP32 determinant.
    float2 extent = float2(bound);
    const float product = conic.x*conic.z, det = product - conic.y*conic.y;
    if (opacities[g] >= 0.f && opacities[g] <= 1.f && conic.x > 0.f && conic.z > 0.f &&
        product > 1.e-30f && product < 1.e30f && det > 0.001f*product) {
        extent = min(extent, sqrt(12.5f*(conic.zx/det)) + 0.25f);
    }
    output[g].extent_x = extent.x; output[g].extent_y = extent.y;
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
    uint g [[thread_position_in_grid]]
) {
    // Histogram initialization shares the projection dispatch. The following
    // dispatch barrier orders these stores before bin2d_count's atomic adds.
    if (g < bounds.x*bounds.y) atomic_store_explicit(tile_counts+g, 0u, memory_order_relaxed);
    if (g >= count) return;
    if (kind) {
        const float2 scale = float2(shape[2*g], shape[2*g+1]);
        project_gaussians_2d_scale_rot_forward_impl(means[g], scale, rotation[g], dims, bounds,
            xy, depth, radii, conics, hits, g);
    } else {
        const float3 elements = float3(shape[3*g], shape[3*g+1], shape[3*g+2]);
        project_gaussians_2d_forward_impl(means[g], elements, dims, bounds,
            xy, depth, radii, conics, hits, g);
    }
    pack_splat(g, xy, conics, colors, opacity, packed);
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

struct RasterTileScratch {
    float4 geometry[64], appearance[64];
    float opacity[64];
    uint column_masks[2][16], row_masks[2][16];
};

// Each SIMD group builds axis coverage masks for 32 consecutive splats.
// A 2x2 pixel group walks its candidate bits in the original Gaussian order.
template<bool Cached = false, bool Build = false>
inline void raster_sum_tile(int2 range, uint2 origin, uint tid, uint lane, uint simd,
    device const int* ids, device const SplatParameters* parameters, threadgroup RasterTileScratch& shared,
    thread float3 (&values)[4], thread int (&last)[4], uint tile = 0,
    device uint* masks = nullptr, device SplatParameters* cached_parameters = nullptr) {
    const int count = min(range.y-range.x, 256);
    const uint col = (tid&7)*2, row = (tid/8)*2;
    for (int base = 0; base < count; base += 64) {
        const bool valid = base+int(tid) < count;
        float2 center = float2(0.f), extent = float2(0.f);
        if (valid) {
            const uint index = range.x+base+tid;
            const SplatParameters item = parameters[Cached ? index : uint(ids[index])];
            if (Build) cached_parameters[index] = item;
            shared.geometry[tid] = item.spatial; shared.appearance[tid] = item.appearance; shared.opacity[tid] = item.opacity;
            center = item.spatial.xy-float2(origin);
            extent = float2(item.extent_x, item.extent_y);
        }
        if (!Cached) {
            const uint bit = valid ? 1u << lane : 0u;
#pragma unroll
            for (uint axis = 0; axis < 16; ++axis) {
                const bool2 outside = abs(center-float(axis)) > extent;
                const uint xs = simd_or(outside.x ? 0u : bit), ys = simd_or(outside.y ? 0u : bit);
                if (lane == 0) {
                    shared.column_masks[simd][axis] = xs;
                    shared.row_masks[simd][axis] = ys;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int group = 0; group < min(2, (count-base+31)/32); ++group) {
            const uint mask_index = tile*512+(base/64)*128+group*64+tid;
            uint mask;
            if (Cached) mask = masks[mask_index];
            else {
                const uint xs = shared.column_masks[group][col] | shared.column_masks[group][col+1];
                const uint ys = shared.row_masks[group][row] | shared.row_masks[group][row+1];
                mask = xs & ys;
            }
            uint accepted = 0;
            while (mask) {
                const uint j = group*32+ctz(mask);
                mask &= mask-1;
                const float4 a = shared.geometry[j], b = shared.appearance[j];
                const float op = shared.opacity[j];
#pragma unroll
                for (uint k = 0; k < 4; ++k) {
                    const float dx = a.x-float(origin.x+col+(k&1));
                    const float dy = a.y-float(origin.y+row+(k/2));
                    const float sigma = 0.5f*((a.z*dx)*dx+b.x*dy*dy)+(a.w*dx)*dy;
                    if (Build) {
                        // A wider sigma=6 bound and cancellation-scaled margin
                        // keep the cache conservative across shader variants.
                        const float magnitude = abs((a.z*dx)*dx)+abs(b.x*dy*dy)+abs((a.w*dx)*dy);
                        if (!(op >= 0.f && op <= 1.f && sigma > 6.f+1.e-4f*(1.f+magnitude)))
                            accepted |= 1u << (j&31);
                        continue;
                    }
                    if (sigma < 0.f || (op >= 0.f && op <= 1.f && sigma > 6.f)) continue;
                    const float alpha = min(1.f, op*exp(-sigma));
                    if (alpha < 1.f/255.f) continue;
                    accepted |= 1u << (j&31);
                    values[k] += b.yzw*alpha;
                    last[k] = range.x+base+j;
                }
            }
            if (Build) masks[mask_index] = accepted;
        }
        if (base+64 < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint2 raster_quad_pixel(uint2 origin, uint tid, uint k) {
    return origin + uint2((tid&7)*2+(k&1), (tid/8)*2+k/2);
}

inline void store_raster_quad(constant RasterParams& p, int2 range, uint2 origin, uint tid,
    device const uint* metadata, device const packed_float3* background,
    device packed_float3* image, device int* final_idx, uint outputs,
    thread float3 (&values)[4], thread int (&last)[4]) {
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
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    store_raster_quad(p, range, origin, tid, metadata, background, image, final_idx, outputs, values, last);
}

kernel void raster_sum_forward_image(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]], device const uint* metadata [[buffer(3)]],
    device const packed_float3* background [[buffer(7)]], device packed_float3* image [[buffer(11)]],
    device int* final_idx [[buffer(13)]], constant uint& outputs [[buffer(14)]],
    device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    store_raster_quad(p, range, origin, tid, metadata, background, image, final_idx, outputs & ~2u, values, last);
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
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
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
    threadgroup RasterTileScratch shared;
    const uint2 origin = uint2(tile%p.tiles_x, tile/p.tiles_x)*16;
    const int2 range = bins[tile];
    float3 values[4] = {};
    int last[4] = {};
    raster_sum_tile(range, origin, tid, lane, simd, ids, parameters, shared, values, last);
    float squared = 0.f;
#pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const uint2 pixel = raster_quad_pixel(origin, tid, k);
        if (pixel.x < p.width && pixel.y < p.height) {
            const uint i = pixel.y*p.width+pixel.x;
            const float3 raw = range.x == range.y && !metadata[0] ? float3(background[0]) : values[k];
            squared += training_pixel_mse(raw, target[i], p.width*p.height, clamp_mask, image[i]);
            if (outputs & 2) final_idx[i] = last[k];
        }
    }
    const float subtotal = simd_sum(squared);
    if (lane == 0) parts[2*tile+simd] = subtotal;
}

inline void gaussian_pixel_gradient(
    float dx, float dy, float cx_dx, float cy_dx, float3 conic, float3 color,
    float opacity, float2 extent, bool bounded, device const packed_float3* image,
    uint pixel, thread float2& xy, thread float3& dc, thread float3& rgb, thread float& dop
) {
    if (abs(dx) > extent.x || abs(dy) > extent.y) return;
    const float sigma = 0.5f*(cx_dx*dx+conic.z*dy*dy)+cy_dx*dy;
    if (sigma < 0.f || (bounded && sigma > 6.f)) return;
    const float vis = exp(-sigma), alpha = min(1.f, opacity*vis);
    if (alpha < 1.f/255.f) return;
    const float3 v = image[pixel];
    if (all(v == 0.f)) return;
    float va = color.x*v.x;
    va += color.y*v.y; va += color.z*v.z;
    const float vs = -opacity*vis*va;
    rgb += alpha*v; dop += vis*va;
    dc += float3(0.5f*vs*dx*dx, 0.5f*vs*dx*dy, 0.5f*vs*dy*dy);
    xy += float2(vs*(cx_dx+conic.y*dy), vs*(cy_dx+conic.z*dy));
}

// A SIMD group owns a Gaussian. Well-conditioned, non-dense supports use a
// compact conservative pixel rectangle. Sensitive or dense cases retain the
// original tile/pixel reduction tree and first-256 selection.
[[max_total_threads_per_threadgroup(128)]]
kernel void raster_sum_backward_gaussian(
    constant RasterParams& p [[buffer(0)]], constant uint& count [[buffer(1)]],
    device const SplatParameters* parameters [[buffer(2)]], device const int* radii [[buffer(3)]],
    device const int* cumulative [[buffer(4)]], device const int* ids [[buffer(5)]],
    device const int2* bins [[buffer(6)]], device const uint* metadata [[buffer(7)]],
    device const packed_float3* grad_image [[buffer(8)]], device float2* grad_xy [[buffer(9)]],
    device packed_float3* grad_conic [[buffer(10)]], device packed_float3* grad_color [[buffer(11)]],
    device float* grad_opacity [[buffer(12)]], uint index [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = index/32;
    if (g >= count) return;
    float2 total_xy = float2(0.f);
    float3 total_conic = float3(0.f), total_color = float3(0.f);
    float total_opacity = 0.f;
    if (metadata[1] == 0 && radii[g] > 0) {
        const SplatParameters item = parameters[g];
        const float4 a = item.spatial, b = item.appearance;
        const float opacity = item.opacity, support = as_type<float>(item.reserved);
        const float2 extent = float2(item.extent_x, item.extent_y);
        const float3 conic = float3(a.zw, b.x), color = b.yzw;
        const bool bounded = opacity >= 0.f && opacity <= 1.f;
        const Dimensions bounds = {p.tiles_x, (p.height+15)/16, 1};
        uint2 first, end;
        get_tile_bbox(a.xy, radii[g], bounds, first, end);
        const float off = abs(conic.y);
        bool compact = isfinite(support) && support < 4096.f &&
            min(conic.x-off, conic.z-off) > 0.05f*(max(conic.x, conic.z)+off);
        if (compact) {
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
            const int start_y = lo_y + (max(lo_y, int(floor(a.y-extent.y)))-lo_y)/2*2;
            for (int base = start_x; base < hi_x; base += 16) {
                const int x = base+int(lane&15);
                if (x >= hi_x) continue;
                const float dx = a.x-float(x), cx_dx = conic.x*dx, cy_dx = conic.y*dx;
                for (int y = start_y+int(lane/16); y < hi_y; y += 2)
                    gaussian_pixel_gradient(dx, a.y-float(y), cx_dx, cy_dx, conic, color, opacity,
                        extent, bounded, grad_image, uint(y)*p.width+uint(x), total_xy, total_conic, total_color, total_opacity);
            }
            total_xy = float2(simd_sum(total_xy.x), simd_sum(total_xy.y));
            total_conic = float3(simd_sum(total_conic.x), simd_sum(total_conic.y), simd_sum(total_conic.z));
            total_color = float3(simd_sum(total_color.x), simd_sum(total_color.y), simd_sum(total_color.z));
            total_opacity = simd_sum(total_opacity);
        } else {
            for (uint ty = first.y; ty < end.y; ++ty) {
                for (uint tx = first.x; tx < end.x; ++tx) {
                    const uint tile = ty*p.tiles_x+tx;
                    const int2 range = bins[tile];
                    if (range.y-range.x > 256) {
                        bool selected = false;
                        for (uint base = 0; base < 256; base += 32)
                            selected = selected || simd_any(ids[range.x+base+lane] == int(g));
                        if (!selected) continue;
                    }
                    const uint x = tx*16+(lane&15), base_y = ty*16+lane/16;
                    const float dx = a.x-float(x), cx_dx = conic.x*dx, cy_dx = conic.y*dx;
                    float2 xy = float2(0.f);
                    float3 dc = float3(0.f), rgb = float3(0.f);
                    float dop = 0.f;
#pragma unroll
                    for (uint row = 0; row < 8; ++row) {
                        const uint y = base_y+2*row;
                        if (x >= p.width || y >= p.height) continue;
                        gaussian_pixel_gradient(dx, a.y-float(y), cx_dx, cy_dx, conic, color, opacity,
                            extent, bounded, grad_image, y*p.width+x, xy, dc, rgb, dop);
                    }
                    xy = float2(simd_sum(xy.x), simd_sum(xy.y));
                    dc = float3(simd_sum(dc.x), simd_sum(dc.y), simd_sum(dc.z));
                    rgb = float3(simd_sum(rgb.x), simd_sum(rgb.y), simd_sum(rgb.z));
                    dop = simd_sum(dop);
                    if (lane == 0) { total_xy += xy; total_conic += dc; total_color += rgb; total_opacity += dop; }
                }
            }
        }
    }
    if (lane == 0) {
        grad_xy[g] = total_xy; grad_conic[g] = packed_float3(total_conic);
        grad_color[g] = packed_float3(total_color); grad_opacity[g] = total_opacity;
    }
}

kernel void project_pack_2d_forward_legacy(
    constant uint& count [[buffer(0)]], constant uint& kind [[buffer(1)]],
    constant Dimensions& dims [[buffer(2)]], constant Dimensions& bounds [[buffer(3)]],
    device const float2* means [[buffer(4)]], device const float* shape [[buffer(5)]],
    device const float* rotation [[buffer(6)]], device const packed_float3* colors [[buffer(7)]],
    device const float* opacity [[buffer(8)]], device float2* xy [[buffer(9)]],
    device float* depth [[buffer(10)]], device int* radii [[buffer(11)]],
    device packed_float3* conics [[buffer(12)]], device int* hits [[buffer(13)]],
    device SplatParameters* packed [[buffer(14)]], uint g [[thread_position_in_grid]]
) {
    if (g >= count) return;
    if (kind) {
        const float2 scale = float2(shape[2*g], shape[2*g+1]);
        project_gaussians_2d_scale_rot_forward_impl(means[g], scale, rotation[g], dims, bounds,
            xy, depth, radii, conics, hits, g);
    } else {
        const float3 elements = float3(shape[3*g], shape[3*g+1], shape[3*g+2]);
        project_gaussians_2d_forward_impl(means[g], elements, dims, bounds,
            xy, depth, radii, conics, hits, g);
    }
    pack_splat(g, xy, conics, colors, opacity, packed);
}
