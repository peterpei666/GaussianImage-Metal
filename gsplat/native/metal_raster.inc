// Metal-only tile kernels. The shared reference kernels remain available above.

struct SplatGradient {
    packed_float2 xy;
    packed_float3 conic;
    packed_float3 color;
    float opacity;
};
static_assert(sizeof(SplatGradient) == 36, "Host scratch allocation must match the gradient layout");

// The same Gaussian is visited from several tiles in ID order, which is sparse
// in the original SoA buffers. Two aligned float4 loads plus opacity keep its
// nine FP32 values in one 48-byte record rather than four separate memory streams.
struct SplatParameters {
    float4 spatial;       // center.xy, conic.xy
    float4 appearance;    // conic.z, color.rgb
    float opacity;
    float extent_x, extent_y;
    uint reserved;
};
static_assert(sizeof(SplatParameters) == 48, "Packed parameter record layout");

kernel void raster_rgb_forward_tiled(
    constant RasterParams& p [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]],
    device const float2* centers [[buffer(3)]],
    device const packed_float3* conics [[buffer(4)]],
    device const packed_float3* colors [[buffer(5)]],
    device const float* opacities [[buffer(6)]],
    device const packed_float3* background [[buffer(7)]],
    device packed_float3* image [[buffer(11)]],
    device float* final_t [[buffer(12)]],
    device int* final_idx [[buffer(13)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    threadgroup float2 local_centers[256];
    threadgroup packed_float3 local_conics[256];
    threadgroup packed_float3 local_colors[256];
    threadgroup float local_opacities[256];
    const int2 range = bins[tile];
    const bool sum = p.mode == Sum;
    const int end = sum ? min(range.y, range.x + 256) : range.y;
    const uint x = (tile % p.tiles_x) * 16 + lane % 16;
    const uint y = (tile / p.tiles_x) * 16 + lane / 16;
    const bool inside = x < p.width && y < p.height;
    bool done = !inside;
    float3 value = float3(0.f);
    float transmittance = 1.f;
    int last = 0;
    for (int batch = range.x; batch < end; batch += 256) {
        const uint count = uint(min(256, end - batch));
        if (lane < count) {
            const int g = ids[batch + lane];
            local_centers[lane] = centers[g];
            local_conics[lane] = conics[g];
            local_colors[lane] = colors[g];
            local_opacities[lane] = opacities[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < count && !done; ++i) {
            const float2 delta = local_centers[i] - float2(x, y);
            const float sigma = spatial_sigma(local_conics[i], delta);
            const float opacity = local_opacities[i];
            if (sigma < 0.f || (opacity >= 0.f && opacity <= 1.f && sigma > 6.f)) continue;
            const float alpha = min(sum ? 1.f : 0.999f, opacity * exp(-sigma));
            if (alpha < 1.f / 255.f) continue;
            const float weight = sum ? alpha : alpha * transmittance;
            if (!sum) {
                const float next = transmittance * (1.f - alpha);
                if (next <= 1e-4f) {
                    done = true;
                    break;
                }
                transmittance = next;
            }
            const float3 color = local_colors[i];
            value.x += color.x * weight;
            value.y += color.y * weight;
            value.z += color.z * weight;
            last = batch + i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (inside) {
        const uint pixel = y * p.width + x;
        if (!sum) value += transmittance * float3(background[0]);
        image[pixel] = packed_float3(value);
        final_t[pixel] = transmittance;
        final_idx[pixel] = last;
    }
}

// BF16 is storage-only: round to nearest even, decode to float for arithmetic.
// Using ushort bits keeps this optional mode available on older Metal versions.
// Geometry gradients feed an ill-conditioned inverse covariance VJP: keep them
// FP32. Only color/opacity partials use BF16 storage.
struct SplatGradientBF16 {
    packed_float2 xy;
    packed_float3 conic;
    ushort values[4];
};
static_assert(sizeof(SplatGradientBF16) == 28, "Mixed BF16 scratch layout");

inline ushort splat_bf16(float value) {
    const uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort((bits >> 16) | 0x40u);
    return ushort((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
inline float splat_float(ushort value) { return as_type<float>(uint(value) << 16); }
inline void store_splat_gradient(device SplatGradient& output, float2 xy, float3 conic,
                                 float3 color, float opacity) {
    output.xy = xy; output.conic = packed_float3(conic);
    output.color = packed_float3(color); output.opacity = opacity;
}
inline void store_splat_gradient(device SplatGradientBF16& output, float2 xy, float3 conic,
                                 float3 color, float opacity) {
    output.xy = xy; output.conic = packed_float3(conic);
    for (uint i = 0; i < 3; ++i) {
        output.values[i] = splat_bf16(color[i]);
    }
    output.values[3] = splat_bf16(opacity);
}
inline SplatGradient load_splat_gradient(device const SplatGradient& input) { return input; }
inline SplatGradient load_splat_gradient(device const SplatGradientBF16& input) {
    SplatGradient value;
    value.xy = input.xy; value.conic = input.conic;
    value.color = packed_float3(splat_float(input.values[0]), splat_float(input.values[1]), splat_float(input.values[2]));
    value.opacity = splat_float(input.values[3]);
    return value;
}

// Each SIMD group integrates one tile/Gaussian pair. Arithmetic stays FP32.
template <typename Partial, bool Packed = false, uint Workers = 8>
inline void raster_sum_backward_partials_impl(
    constant RasterParams& p,
    device const int* ids,
    device const int2* bins,
    device const float2* centers,
    device const packed_float3* conics,
    device const packed_float3* colors,
    device const float* opacities,
    device const int* final_idx,
    device const packed_float3* grad_image,
    device Partial* partials,
    device atomic_int* heads,
    device int* next,
    uint tile,
    uint tid,
    uint lane,
    uint simd, threadgroup packed_float3* incoming, threadgroup int* last,
    device const SplatParameters* parameters
) {
    const uint base_x = (tile % p.tiles_x) * 16;
    const uint base_y = (tile / p.tiles_x) * 16;
    // An exactly zero incoming RGB gradient contributes zero to all nine
    // outputs. Fold its mask into the already-tested final-index lookup.
    for (uint pixel = tid; pixel < 256; pixel += Workers*32) {
        const uint x = base_x+pixel%16, y = base_y+pixel/16;
        const bool inside = x < p.width && y < p.height;
        const float3 gradient = inside ? float3(grad_image[y*p.width+x]) : float3(0.f);
        incoming[pixel] = packed_float3(gradient);
        last[pixel] = inside && any(gradient != 0.f) ? final_idx[y*p.width+x] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int2 range = bins[tile];
    for (int index = range.x + int(simd); index < range.y; index += Workers) {
        const int g = Packed ? 0 : ids[index];
        float2 center;
        float3 conic, color;
        float opacity;
        if (Packed) {
            const float4 a = parameters[index].spatial, b = parameters[index].appearance;
            center = a.xy; conic = float3(a.zw, b.x);
            color = b.yzw; opacity = parameters[index].opacity;
        } else {
            center = centers[g]; conic = conics[g];
            color = colors[g]; opacity = opacities[g];
        }
        const float dx = center.x-float(base_x+(lane&15));
        const float cx_dx = conic.x*dx, cy_dx = conic.y*dx;
        const bool bounded_opacity = opacity >= 0.f && opacity <= 1.f;
        float2 xy_gradient = float2(0.f);
        float3 conic_gradient = float3(0.f);
        float3 color_gradient = float3(0.f);
        float opacity_gradient = 0.f;
#pragma unroll
        for (uint row = 0; row < 8; ++row) {
            const uint pixel = lane+row*32;
            if (index > last[pixel]) continue;
            const float dy = center.y-float(base_y+pixel/16);
            const float sigma = 0.5f*(cx_dx*dx+conic.z*dy*dy)+cy_dx*dy;
            // A conservative shortcut for the existing alpha cutoff, not a new
            // support radius: exp(-6) < 1/255 for every opacity in [0, 1].
            // Borderline values still use the original exp and alpha test.
            if (sigma < 0.f || (bounded_opacity && sigma > 6.f)) continue;
            const float vis = exp(-sigma);
            const float alpha = min(1.f, opacity * vis);
            if (sigma < 0.f || alpha < 1.f / 255.f) continue;
            const float3 v = incoming[pixel];
            float v_alpha = color.x * v.x;
            v_alpha += color.y * v.y;
            v_alpha += color.z * v.z;
            const float v_sigma = -opacity * vis * v_alpha;
            color_gradient += alpha * v;
            opacity_gradient += vis * v_alpha;
            conic_gradient += float3(
                0.5f * v_sigma * dx * dx,
                0.5f * v_sigma * dx * dy,
                0.5f * v_sigma * dy * dy
            );
            xy_gradient += float2(
                v_sigma * (cx_dx + conic.y * dy),
                v_sigma * (cy_dx + conic.z * dy)
            );
        }
        xy_gradient = float2(simd_sum(xy_gradient.x), simd_sum(xy_gradient.y));
        conic_gradient = float3(simd_sum(conic_gradient.x), simd_sum(conic_gradient.y), simd_sum(conic_gradient.z));
        color_gradient = float3(simd_sum(color_gradient.x), simd_sum(color_gradient.y), simd_sum(color_gradient.z));
        opacity_gradient = simd_sum(opacity_gradient);
        if (lane == 0) {
            const uint output = uint(index);
            store_splat_gradient(partials[output], xy_gradient, conic_gradient,
                                 color_gradient, opacity_gradient);
            // Only integer list construction is atomic, once per intersection.
            if (!Packed) next[index] = atomic_exchange_explicit(heads + g, index, memory_order_relaxed);
        }
    }
}

kernel void raster_sum_backward_partials(
    constant RasterParams& p [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]],
    device const float2* centers [[buffer(3)]],
    device const packed_float3* conics [[buffer(4)]],
    device const packed_float3* colors [[buffer(5)]],
    device const float* opacities [[buffer(6)]],
    device const int* final_idx [[buffer(12)]],
    device const packed_float3* grad_image [[buffer(13)]],
    device SplatGradient* partials [[buffer(23)]],
    device atomic_int* heads [[buffer(24)]],
    device int* next [[buffer(25)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup packed_float3 incoming[256];
    threadgroup int last[256];
    raster_sum_backward_partials_impl(p, ids, bins, centers, conics, colors, opacities, final_idx, grad_image, partials, heads, next, tile, tid, lane, simd, incoming, last, nullptr);
}

kernel void raster_sum_backward_partials_bf16(
    constant RasterParams& p [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]],
    device const float2* centers [[buffer(3)]],
    device const packed_float3* conics [[buffer(4)]],
    device const packed_float3* colors [[buffer(5)]],
    device const float* opacities [[buffer(6)]],
    device const int* final_idx [[buffer(12)]],
    device const packed_float3* grad_image [[buffer(13)]],
    device SplatGradientBF16* partials [[buffer(23)]],
    device atomic_int* heads [[buffer(24)]],
    device int* next [[buffer(25)]],
    device const uint* metadata [[buffer(26)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    if (metadata[1]) return;
    threadgroup packed_float3 incoming[256];
    threadgroup int last[256];
    raster_sum_backward_partials_impl(p, ids, bins, centers, conics, colors, opacities, final_idx, grad_image, partials, heads, next, tile, tid, lane, simd, incoming, last, nullptr);
}

template <typename Partial>
inline void raster_sum_backward_reduce_impl(
    constant uint& count,
    device const Partial* partials,
    device const int* heads,
    device const int* next,
    device float2* grad_xy,
    device packed_float3* grad_conic,
    device packed_float3* grad_color,
    device float* grad_opacity,
    uint g
) {
    if (g >= count) return;
    float2 xy = float2(0.f);
    float3 conic = float3(0.f);
    float3 color = float3(0.f);
    float opacity = 0.f;
    for (int index = heads[g]; index >= 0; index = next[index]) {
        const SplatGradient value = load_splat_gradient(partials[index]);
        xy += float2(value.xy);
        conic += float3(value.conic);
        color += float3(value.color);
        opacity += value.opacity;
    }
    grad_xy[g] = xy;
    grad_conic[g] = packed_float3(conic);
    grad_color[g] = packed_float3(color);
    grad_opacity[g] = opacity;
}

kernel void raster_sum_backward_reduce(
    constant uint& count [[buffer(0)]],
    device const SplatGradient* partials [[buffer(1)]],
    device const int* heads [[buffer(2)]],
    device const int* next [[buffer(3)]],
    device float2* grad_xy [[buffer(4)]],
    device packed_float3* grad_conic [[buffer(5)]],
    device packed_float3* grad_color [[buffer(6)]],
    device float* grad_opacity [[buffer(7)]],
    uint g [[thread_position_in_grid]]
) {
    raster_sum_backward_reduce_impl(count, partials, heads, next, grad_xy, grad_conic, grad_color, grad_opacity, g);
}

kernel void raster_sum_backward_reduce_bf16(
    constant uint& count [[buffer(0)]],
    device const SplatGradientBF16* partials [[buffer(1)]],
    device const int* heads [[buffer(2)]],
    device const int* next [[buffer(3)]],
    device float2* grad_xy [[buffer(4)]],
    device packed_float3* grad_conic [[buffer(5)]],
    device packed_float3* grad_color [[buffer(6)]],
    device float* grad_opacity [[buffer(7)]],
    uint g [[thread_position_in_grid]]
) {
    raster_sum_backward_reduce_impl(count, partials, heads, next, grad_xy, grad_conic, grad_color, grad_opacity, g);
}


kernel void raster_rgb_backward_tiled(
    constant RasterParams& p [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const int2* bins [[buffer(2)]],
    device const float2* centers [[buffer(3)]],
    device const packed_float3* conics [[buffer(4)]],
    device const packed_float3* colors [[buffer(5)]],
    device const float* opacities [[buffer(6)]],
    device const packed_float3* background [[buffer(7)]],
    device const float* final_t [[buffer(11)]],
    device const int* final_idx [[buffer(12)]],
    device const packed_float3* grad_image [[buffer(13)]],
    device const float* grad_alpha [[buffer(14)]],
    device float* grad_xy [[buffer(15)]],
    device float* grad_conic [[buffer(16)]],
    device float* grad_color [[buffer(17)]],
    device float* grad_opacity [[buffer(18)]],
    uint tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup int local_ids[256];
    threadgroup float2 local_centers[256];
    threadgroup packed_float3 local_conics[256];
    threadgroup packed_float3 local_colors[256];
    threadgroup float local_opacities[256];
    const uint x = (tile % p.tiles_x) * 16 + tid % 16;
    const uint y = (tile / p.tiles_x) * 16 + tid / 16;
    const bool inside = x < p.width && y < p.height;
    const uint pixel = inside ? y * p.width + x : 0;
    const int last = inside ? final_idx[pixel] : -1;
    const float final_transmittance = inside ? final_t[pixel] : 1.f;
    const float3 v = inside ? float3(grad_image[pixel]) : float3(0.f);
    const float v_output_alpha = inside ? grad_alpha[pixel] : 0.f;
    const float3 bg = background[0];
    float transmittance = final_transmittance;
    float3 behind = float3(0.f);
    const int2 range = bins[tile];
    for (int batch = range.y - 1; batch >= range.x; batch -= 256) {
        const uint count = uint(min(256, batch + 1 - range.x));
        if (tid < count) {
            const int g = ids[batch - tid];
            local_ids[tid] = g;
            local_centers[tid] = centers[g];
            local_conics[tid] = conics[g];
            local_colors[tid] = colors[g];
            local_opacities[tid] = opacities[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < count; ++i) {
            const float3 conic = local_conics[i];
            const float3 color = local_colors[i];
            const float opacity = local_opacities[i];
            const float2 delta = local_centers[i] - float2(x, y);
            float2 d_xy = float2(0.f);
            float3 d_conic = float3(0.f), d_color = float3(0.f);
            float d_opacity = 0.f;
            bool contributes = false;
            if (inside && batch - int(i) <= last) {
                const float sigma = spatial_sigma(conic, delta);
                const float vis = exp(-sigma);
                const float alpha = min(0.99f, opacity * vis);
                if (sigma >= 0.f && alpha >= 1.f / 255.f) {
                    contributes = true;
                    const float inverse = 1.f / (1.f - alpha);
                    transmittance *= inverse;
                    const float factor = alpha * transmittance;
                    float v_alpha = (color.x * transmittance - behind.x * inverse) * v.x;
                    v_alpha += (color.y * transmittance - behind.y * inverse) * v.y;
                    v_alpha += (color.z * transmittance - behind.z * inverse) * v.z;
                    v_alpha += final_transmittance * inverse * v_output_alpha;
                    v_alpha += -final_transmittance * inverse * bg.x * v.x;
                    v_alpha += -final_transmittance * inverse * bg.y * v.y;
                    v_alpha += -final_transmittance * inverse * bg.z * v.z;
                    behind += color * factor;
                    d_color = factor * v;
                    d_opacity = vis * v_alpha;
                    const float v_sigma = -opacity * vis * v_alpha;
                    d_conic = float3(0.5f * v_sigma * delta.x * delta.x,
                                     0.5f * v_sigma * delta.x * delta.y,
                                     0.5f * v_sigma * delta.y * delta.y);
                    d_xy = float2(v_sigma * (conic.x * delta.x + conic.y * delta.y),
                                  v_sigma * (conic.y * delta.x + conic.z * delta.y));
                }
            }
            if (!simd_any(contributes)) continue;
            d_xy = float2(simd_sum(d_xy.x), simd_sum(d_xy.y));
            d_conic = float3(simd_sum(d_conic.x), simd_sum(d_conic.y), simd_sum(d_conic.z));
            d_color = float3(simd_sum(d_color.x), simd_sum(d_color.y), simd_sum(d_color.z));
            d_opacity = simd_sum(d_opacity);
            if (lane == 0) {
                const int g = local_ids[i];
                add_gradient(grad_xy + 2 * g, d_xy.x);
                add_gradient(grad_xy + 2 * g + 1, d_xy.y);
                add_gradient(grad_conic + 3 * g, d_conic.x);
                add_gradient(grad_conic + 3 * g + 1, d_conic.y);
                add_gradient(grad_conic + 3 * g + 2, d_conic.z);
                add_gradient(grad_color + 3 * g, d_color.x);
                add_gradient(grad_color + 3 * g + 1, d_color.y);
                add_gradient(grad_color + 3 * g + 2, d_color.z);
                add_gradient(grad_opacity + g, d_opacity);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
