// Metal-only tile kernels. The shared reference kernels remain available above.

struct SplatGradient {
    packed_float2 xy;
    packed_float3 conic;
    packed_float3 color;
    float opacity;
};
static_assert(sizeof(SplatGradient) == 36, "Host scratch allocation must match the gradient layout");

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
            const float alpha = min(sum ? 1.f : 0.999f, local_opacities[i] * exp(-sigma));
            if (sigma < 0.f || alpha < 1.f / 255.f) continue;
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

// Each SIMD group integrates one tile/Gaussian pair. Its lanes read adjacent
// image gradients, then reduce all 256 pixel contributions before writing once.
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
    const uint base_x = (tile % p.tiles_x) * 16;
    const uint base_y = (tile / p.tiles_x) * 16;
    const uint x = base_x + tid % 16;
    const uint y = base_y + tid / 16;
    const bool inside = x < p.width && y < p.height;
    incoming[tid] = inside ? grad_image[y * p.width + x] : packed_float3(0.f);
    last[tid] = inside ? final_idx[y * p.width + x] : -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int2 range = bins[tile];
    for (int index = range.x + int(simd); index < range.y; index += 8) {
        const int g = ids[index];
        const float2 center = centers[g];
        const float3 conic = conics[g];
        const float3 color = colors[g];
        const float opacity = opacities[g];
        float2 xy_gradient = float2(0.f);
        float3 conic_gradient = float3(0.f);
        float3 color_gradient = float3(0.f);
        float opacity_gradient = 0.f;
        for (uint pixel = lane; pixel < 256; pixel += 32) {
            if (index > last[pixel]) continue;
            const float2 delta = center - float2(base_x + pixel % 16, base_y + pixel / 16);
            const float sigma = spatial_sigma(conic, delta);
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
                0.5f * v_sigma * delta.x * delta.x,
                0.5f * v_sigma * delta.x * delta.y,
                0.5f * v_sigma * delta.y * delta.y
            );
            xy_gradient += float2(
                v_sigma * (conic.x * delta.x + conic.y * delta.y),
                v_sigma * (conic.y * delta.x + conic.z * delta.y)
            );
        }
        xy_gradient = float2(simd_sum(xy_gradient.x), simd_sum(xy_gradient.y));
        conic_gradient = float3(simd_sum(conic_gradient.x), simd_sum(conic_gradient.y), simd_sum(conic_gradient.z));
        color_gradient = float3(simd_sum(color_gradient.x), simd_sum(color_gradient.y), simd_sum(color_gradient.z));
        opacity_gradient = simd_sum(opacity_gradient);
        if (lane == 0) {
            partials[index].xy = xy_gradient;
            partials[index].conic = packed_float3(conic_gradient);
            partials[index].color = packed_float3(color_gradient);
            partials[index].opacity = opacity_gradient;
            // Only integer list construction is atomic, once per intersection.
            next[index] = atomic_exchange_explicit(heads + g, index, memory_order_relaxed);
        }
    }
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
    if (g >= count) return;
    float2 xy = float2(0.f);
    float3 conic = float3(0.f);
    float3 color = float3(0.f);
    float opacity = 0.f;
    for (int index = heads[g]; index >= 0; index = next[index]) {
        xy += float2(partials[index].xy);
        conic += float3(partials[index].conic);
        color += float3(partials[index].color);
        opacity += partials[index].opacity;
    }
    grad_xy[g] = xy;
    grad_conic[g] = packed_float3(conic);
    grad_color[g] = packed_float3(color);
    grad_opacity[g] = opacity;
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
