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
    output[g].gaussian = g; output[g].partial = 0;
    // Gershgorin lower bound of the actual FP32 conic. The conditioning guard
    // and sigma margin (8 vs 6) make this a conservative zero-contribution box.
    const float off = abs(conic.y);
    const float lower = min(conic.x-off, conic.z-off);
    const float upper = max(conic.x, conic.z)+off;
    float bound = INFINITY;
    if (opacities[g] >= 0.f && opacities[g] <= 1.f && isfinite(upper) && lower > upper*0.001f)
        bound = ceil(sqrt(16.f/lower))+1.f;
    output[g].reserved = as_type<uint>(bound);
}

kernel void gather_tile_parameters(
    device const uint* metadata [[buffer(0)]], device const int* ids [[buffer(1)]],
    device const SplatParameters* parameters [[buffer(2)]],
    device SplatParameters* tiles [[buffer(3)]], uint i [[thread_position_in_grid]]
) {
    if (metadata[1] || i >= metadata[0]) return;
    SplatParameters value = parameters[ids[i]];
    value.gaussian = ids[i];
    value.partial = i;
    tiles[i] = value;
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

[[max_total_threads_per_threadgroup(64)]]
kernel void raster_sum_forward_batched(
    constant RasterParams& p [[buffer(0)]], device const int* ids [[buffer(1)]], device const int2* bins [[buffer(2)]],
    device packed_float3* image [[buffer(11)]], device float* final_t [[buffer(12)]],
    device int* final_idx [[buffer(13)]], device const SplatParameters* parameters [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float4 geometry[64], appearance[64];
    threadgroup float opacity[64], bound[64];
    const uint x = (tile%p.tiles_x)*16+(tid&15), y0 = (tile/p.tiles_x)*16+tid/16;
    float3 values[4] = {float3(0.f), float3(0.f), float3(0.f), float3(0.f)};
    int last[4] = {0, 0, 0, 0};
    const int2 range = bins[tile];
    const uint count = uint(min(256, range.y-range.x));
    for (uint batch = 0; batch < count; batch += 64) {
        const uint size = min(64u, count-batch);
        if (tid < size) {
            const SplatParameters value = parameters[ids[range.x+batch+tid]];
            geometry[tid] = value.spatial; appearance[tid] = value.appearance; opacity[tid] = value.opacity;
            bound[tid] = as_type<float>(value.reserved);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < size; ++j) {
            const float4 a = geometry[j], b = appearance[j];
            const float op = opacity[j], dx = a.x-float(x);
            const float support = bound[j];
            const float cx_dx = a.z*dx, cy_dx = a.w*dx;
            const bool bounded = op >= 0.f && op <= 1.f;
#pragma unroll
            for (uint k = 0; k < 4; ++k) {
                if (x >= p.width || y0+4*k >= p.height) continue;
                const float dy = a.y-float(y0+4*k);
                if (abs(dx) > support || abs(dy) > support) continue;
                const float sigma = 0.5f*(cx_dx*dx+b.x*dy*dy)+cy_dx*dy;
                if (sigma < 0.f || (bounded && sigma > 6.f)) continue;
                const float alpha = min(1.f, op*exp(-sigma));
                if (alpha < 1.f/255.f) continue;
                values[k].x += b.y*alpha; values[k].y += b.z*alpha; values[k].z += b.w*alpha;
                last[k] = range.x+batch+j;
            }
        }
        if (batch+64 < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint k = 0; k < 4; ++k) {
        const uint y = y0+4*k;
        if (x < p.width && y < p.height) {
            const uint pixel = y*p.width+x;
            image[pixel] = packed_float3(values[k]); final_t[pixel] = 1.f; final_idx[pixel] = last[k];
        }
    }
}

inline void gaussian_pixel_gradient(
    float dx, float dy, float cx_dx, float cy_dx, float3 conic, float3 color,
    float opacity, float support, bool bounded, device const packed_float3* image,
    uint pixel, thread float2& xy, thread float3& dc, thread float3& rgb, thread float& dop
) {
    if (abs(dx) > support || abs(dy) > support) return;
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
            const int hi_x = min(int(p.width), min(int(end.x*16), int(ceil(a.x+support))+1));
            const int hi_y = min(int(p.height), min(int(end.y*16), int(ceil(a.y+support))+1));
            for (int base = lo_x; base < hi_x; base += 16) {
                const int x = base+int(lane&15);
                if (x >= hi_x) continue;
                const float dx = a.x-float(x), cx_dx = conic.x*dx, cy_dx = conic.y*dx;
                for (int y = lo_y+int(lane/16); y < hi_y; y += 2)
                    gaussian_pixel_gradient(dx, a.y-float(y), cx_dx, cy_dx, conic, color, opacity,
                        support, bounded, grad_image, uint(y)*p.width+uint(x), total_xy, total_conic, total_color, total_opacity);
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
                            support, bounded, grad_image, y*p.width+x, xy, dc, rgb, dop);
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
