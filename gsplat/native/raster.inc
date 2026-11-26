// Derived from the GaussianImage gsplat rasterizers. See ../LICENSE.
// Each invocation processes one pixel using its tile's sorted Gaussian list.

enum RasterMode : unsigned { Composited, Sum, Generalized, Video, FullSum };

struct RasterParams {
    unsigned width, height, block_width, block_height, tiles_x, channels, mode;
    float time, visibility_threshold;
};

inline int2 pixel_tile(const RasterParams p, unsigned pixel, DEVICE const int2* bins) {
    const unsigned x = pixel % p.width;
    const unsigned y = pixel / p.width;
    return bins[(y / p.block_height) * p.tiles_x + x / p.block_width];
}

inline bool additive(const RasterParams p) {
    return p.mode == Sum || p.mode == Generalized || p.mode == FullSum;
}

inline float spatial_sigma(float3 conic, float2 d) {
    return 0.5f * (conic.x * d.x * d.x + conic.z * d.y * d.y) + conic.y * d.x * d.y;
}

inline float conic_distance(float3 conic, float2 d) {
    return conic.x * d.x * d.x + conic.z * d.y * d.y + 2.f * conic.y * d.x * d.y;
}

KERNEL void raster_forward(
    PARAM RasterParams& p BUFFER(0),
    DEVICE const int* gaussian_ids BUFFER(1),
    DEVICE const int2* bins BUFFER(2),
    DEVICE const float2* centers BUFFER(3),
    DEVICE const packed_float3* conics BUFFER(4),
    DEVICE const float* colors BUFFER(5),
    DEVICE const float* opacities BUFFER(6),
    DEVICE const float* background BUFFER(7),
    DEVICE const float* beta BUFFER(8),
    DEVICE const float* means_t BUFFER(9),
    DEVICE const float* lambda BUFFER(10),
    DEVICE float* image BUFFER(11),
    DEVICE float* final_transmittance BUFFER(12),
    DEVICE int* final_index BUFFER(13),
    unsigned pixel GRID_INDEX
) {
    const float2 position = float2(float(pixel % p.width), float(pixel / p.width));
    const int2 range = pixel_tile(p, pixel, bins);
    const bool is_sum = additive(p);
    const bool rgb = p.channels == 3;
    // The upstream RGB sum kernels visit only the first batch in each tile.
    const int end = is_sum && rgb && p.mode != FullSum ? min(range.y, range.x + BLOCK_X * BLOCK_Y) : range.y;
    float transmittance = 1.f;
    int last = 0;
    int index = range.x;
    for (; index < end; ++index) {
        const int g = gaussian_ids[index];
        const float2 delta = centers[g] - position;
        const float3 conic = conics[g];
        const float sigma = p.mode == Generalized
            ? 0.5f * pow(conic_distance(conic, delta), beta[g] / 2.f)
            : spatial_sigma(conic, delta);
        float decay = 0.f;
        if (p.mode == Video) {
            const float dt = p.time - means_t[g];
            decay = 0.5f * lambda[g] * dt * dt;
            if (decay > p.visibility_threshold) continue;
        }
        const float alpha = min(is_sum ? 1.f : 0.999f, opacities[g] * exp(-sigma - decay));
        if (sigma < 0.f || alpha < 1.f / 255.f) continue;

        const float weight = is_sum ? alpha : alpha * transmittance;
        if (!is_sum) {
            const float next = transmittance * (1.f - alpha);
            if (next <= 1e-4f) break;
            transmittance = next;
        }
        for (unsigned c = 0; c < p.channels; ++c) {
            image[pixel * p.channels + c] += colors[g * p.channels + c] * weight;
        }
        last = index;
    }
    if (!is_sum) {
        for (unsigned c = 0; c < p.channels; ++c) {
            image[pixel * p.channels + c] += transmittance * background[c];
        }
    }
    final_transmittance[pixel] = transmittance;
    final_index[pixel] = rgb ? last : index - 1;
}

KERNEL void raster_backward(
    PARAM RasterParams& p BUFFER(0),
    DEVICE const int* gaussian_ids BUFFER(1),
    DEVICE const int2* bins BUFFER(2),
    DEVICE const float2* centers BUFFER(3),
    DEVICE const packed_float3* conics BUFFER(4),
    DEVICE const float* colors BUFFER(5),
    DEVICE const float* opacities BUFFER(6),
    DEVICE const float* background BUFFER(7),
    DEVICE const float* beta BUFFER(8),
    DEVICE const float* means_t BUFFER(9),
    DEVICE const float* lambda BUFFER(10),
    DEVICE const float* final_transmittance BUFFER(11),
    DEVICE const int* final_index BUFFER(12),
    DEVICE const float* grad_image BUFFER(13),
    DEVICE const float* grad_alpha BUFFER(14),
    DEVICE float* grad_xy BUFFER(15),
    DEVICE float* grad_conic BUFFER(16),
    DEVICE float* grad_color BUFFER(17),
    DEVICE float* grad_opacity BUFFER(18),
    DEVICE float* grad_beta BUFFER(19),
    DEVICE float* grad_means_t BUFFER(20),
    DEVICE float* grad_lambda BUFFER(21),
    DEVICE float* workspace BUFFER(22),
    unsigned pixel GRID_INDEX
) {
    const float2 position = float2(float(pixel % p.width), float(pixel / p.width));
    const int2 range = pixel_tile(p, pixel, bins);
    const bool is_sum = additive(p);
    const bool rgb = p.channels == 3;
    const float final_t = final_transmittance[pixel];
    float transmittance = final_t;
    float rgb_sum[3] = {0.f, 0.f, 0.f};
    // The upstream N-channel reverse pass begins one index before final_index.
    int index = min(range.y - 1, final_index[pixel] - (rgb ? 0 : 1));
    for (; index >= range.x; --index) {
        const int g = gaussian_ids[index];
        const float2 delta = centers[g] - position;
        const float3 conic = conics[g];
        const float distance = p.mode == Generalized ? conic_distance(conic, delta) : 0.f;
        const float sigma = p.mode == Generalized
            ? 0.5f * pow(distance, beta[g] / 2.f)
            : spatial_sigma(conic, delta);
        float decay = 0.f;
        float dt = 0.f;
        if (p.mode == Video) {
            dt = p.time - means_t[g];
            decay = 0.5f * lambda[g] * dt * dt;
            if (decay > p.visibility_threshold) continue;
        }
        const float vis = exp(-sigma - decay);
        const float alpha = min(is_sum ? 1.f : 0.99f, opacities[g] * vis);
        if (sigma < 0.f || alpha < 1.f / 255.f) continue;

        float inverse = 1.f;
        if (!is_sum) {
            inverse = 1.f / (1.f - alpha);
            transmittance *= inverse;
        }
        const float factor = is_sum ? alpha : alpha * transmittance;
        float v_alpha = 0.f;
        for (unsigned c = 0; c < p.channels; ++c) {
            const unsigned color_id = g * p.channels + c;
            const unsigned pixel_id = pixel * p.channels + c;
            const float incoming = grad_image[pixel_id];
            const float color = colors[color_id];
            add_gradient(grad_color + color_id, factor * incoming);
            if (is_sum) {
                v_alpha += color * incoming;
            } else {
                const float behind = rgb ? rgb_sum[c] : workspace[pixel_id];
                v_alpha += (color * transmittance - behind * inverse) * incoming;
                if (!rgb) v_alpha += -final_t * inverse * background[c] * incoming;
                if (rgb) rgb_sum[c] += color * factor;
                else workspace[pixel_id] += color * factor;
            }
        }
        if (!is_sum) {
            v_alpha += final_t * inverse * grad_alpha[pixel];
            if (rgb) {
                for (unsigned c = 0; c < p.channels; ++c) {
                    v_alpha += -final_t * inverse * background[c] * grad_image[pixel * p.channels + c];
                }
            }
        }

        const float v_sigma = -opacities[g] * vis * v_alpha;
        const float shape_factor = p.mode == Generalized ? 0.5f * pow(distance, beta[g] / 2.f - 1.f) : 1.f;
        const float v_shape = v_sigma * shape_factor;
        add_gradient(grad_opacity + g, vis * v_alpha);
        add_gradient(grad_conic + 3 * g, 0.5f * v_shape * delta.x * delta.x);
        add_gradient(grad_conic + 3 * g + 1, 0.5f * v_shape * delta.x * delta.y);
        add_gradient(grad_conic + 3 * g + 2, 0.5f * v_shape * delta.y * delta.y);
        add_gradient(grad_xy + 2 * g, v_shape * (conic.x * delta.x + conic.y * delta.y));
        add_gradient(grad_xy + 2 * g + 1, v_shape * (conic.y * delta.x + conic.z * delta.y));
        if (p.mode == Generalized) {
            add_gradient(grad_beta + g, v_sigma * 0.5f * sigma * log(distance));
        }
        if (p.mode == Video) {
            add_gradient(grad_means_t + g, -v_sigma * dt * lambda[g]);
            add_gradient(grad_lambda + g, v_sigma * 0.5f * dt * dt);
        }
    }
}
