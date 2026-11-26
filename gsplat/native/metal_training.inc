// Full-precision parameter transforms, MSE/clamp backward and Adan updates.
// Adan update derived from optimizer.py, Copyright 2022 Garena Online Private
// Limited, licensed under Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
struct TrainingOptions {
    uint count, kind, step, bf16;
    float lr, beta1, beta2, beta3, eps, weight_decay;
    float step_size, step_size_diff, correction3_sqrt;
    uint no_prox;
    float complement1, complement2, complement3, decay_factor;
    uint clamp_mask, bound_stride;
};

kernel void training_transform(
    constant TrainingOptions& p [[buffer(0)]],
    device const float* parameters [[buffer(1)]],
    device const float* bound [[buffer(2)]],
    device float* means [[buffer(3)]], device float* shape [[buffer(4)]],
    device float* rotation [[buffer(5)]], device float* colors [[buffer(6)]],
    device const uint* batch_state [[buffer(7)]], constant uint& batched [[buffer(8)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.count || (batched && batch_state[0])) return;
    const uint n = p.count, dimensions = p.kind ? 2 : 3;
    for (uint c = 0; c < 2; ++c) means[2*i+c] = tanh(parameters[2*i+c]);
    for (uint c = 0; c < dimensions; ++c) {
        const float value = parameters[2*n + dimensions*i+c] + bound[p.bound_stride*i+c];
        shape[dimensions*i+c] = p.kind ? abs(value) : value;
    }
    if (p.kind) {
        const float sigmoid = 1.f / (1.f + exp(-parameters[4*n+i]));
        rotation[i] = (sigmoid * 2.f) * M_PI_F;
    }
    for (uint c = 0; c < 3; ++c) colors[3*i+c] = parameters[5*n + 3*i+c];
}

// Each pixel owns its image read and gradient write. Boundary behavior is probed
// from the installed PyTorch (it differs between versions); targets stay FP32.
inline float sum_training_group(float value, uint tid, threadgroup float* sums) {
    const float subtotal = simd_sum(value);
    if ((tid & 31) == 0) sums[tid/32] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(tid < 8 ? sums[tid] : 0.f);
}

inline float training_pixel_mse(float3 raw, float3 target, uint pixels, uint clamp_mask,
                                device packed_float3& output) {
    const float3 difference = clamp(raw, 0.f, 1.f) - target;
    const float squared = difference.x*difference.x + difference.y*difference.y + difference.z*difference.z;
    const float3 gradient = difference * (2.f / float(3*pixels));
    const bool3 lower = (raw > 0.f) | ((raw == 0.f) & bool(clamp_mask & 1));
    const bool3 upper = (raw < 1.f) | ((raw == 1.f) & bool(clamp_mask & 2));
    output = packed_float3(select(float3(0.f), gradient, lower & upper));
    return squared;
}

kernel void training_mse_gradient(
    constant uint& pixels [[buffer(0)]],
    device packed_float3* image [[buffer(1)]],
    device const packed_float3* target [[buffer(2)]],
    device float* block_losses [[buffer(3)]],
    constant uint& clamp_mask [[buffer(4)]],
    uint i [[thread_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]]
) {
    threadgroup float sums[8];
    float squared = 0.f;
    if (i < pixels) {
        const float3 raw = image[i];
        squared = training_pixel_mse(raw, target[i], pixels, clamp_mask, image[i]);
    }
    const float total = sum_training_group(squared, tid, sums);
    if (tid == 0) block_losses[group] = total;
}

kernel void training_mse_reduce(
    constant uint& pixels [[buffer(0)]], device const float* blocks [[buffer(1)]],
    device float* loss [[buffer(2)]], constant uint& count [[buffer(3)]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sums[8];
    float subtotal = 0.f;
    for (uint i = tid; i < count; i += 256) subtotal += blocks[i];
    const float total = sum_training_group(subtotal, tid, sums);
    if (tid == 0) loss[0] = total / float(pixels*3);
}

kernel void training_projection_backward(
    constant TrainingOptions& p [[buffer(0)]],
    device const float* parameters [[buffer(1)]], device const float2* means [[buffer(2)]],
    device const float* bound [[buffer(3)]], device const float* shape [[buffer(4)]],
    device const float* rotation [[buffer(5)]], device const packed_float3* conic [[buffer(6)]],
    device const packed_float3* grad_conic [[buffer(7)]], device const float2* grad_xy [[buffer(8)]],
    device const int* radii [[buffer(9)]], device const packed_float3* grad_color [[buffer(10)]],
    device float* gradients [[buffer(11)]], device const uint* batch_state [[buffer(12)]],
    constant uint& batched [[buffer(13)]], constant Dimensions& dims [[buffer(14)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.count || (batched && batch_state[0])) return;
    const uint n = p.count, dimensions = p.kind ? 2 : 3;
    float2 grad_mean = float2(0.f);
    float3 grad_shape = float3(0.f);
    if (radii[i] > 0) {
        float3 covariance_gradient;
        cov2d_to_conic_vjp(conic[i], grad_conic[i], covariance_gradient);
        grad_mean = grad_xy[i] * float2(0.5f*dims.x, 0.5f*dims.y);
        if (p.kind) {
            const float2 scale = float2(shape[2*i], shape[2*i+1]);
            grad_shape = rs_projection_gradient(scale, rotation[i], covariance_gradient);
        } else {
            const float3 elements = float3(shape[3*i], shape[3*i+1], shape[3*i+2]);
            grad_shape = cholesky_projection_gradient(elements, covariance_gradient);
        }
    }
    const float2 mean = means[i];
    const float2 position = grad_mean * (1.f - mean*mean);
    gradients[2*i] = position.x;
    gradients[2*i+1] = position.y;
    for (uint c = 0; c < dimensions; ++c) {
        const uint index = dimensions*i+c;
        const float raw = parameters[2*n+index] + bound[p.bound_stride*i+c];
        gradients[2*n+index] = grad_shape[c] * (p.kind ? sign(raw) : 1.f);
    }
    if (p.kind) {
        const float sigmoid = 1.f / (1.f + exp(-parameters[4*n+i]));
        // Apply pi and two in the same order as the scale/rotation transform.
        float gradient = (grad_shape.z * M_PI_F) * 2.f;
        gradient = gradient * (1.f - sigmoid) * sigmoid;
        gradients[4*n+i] = gradient;
    }
    reinterpret_cast<device packed_float3*>(gradients+5*n)[i] = grad_color[i];
}

kernel void training_adan(
    constant TrainingOptions& p [[buffer(0)]], device float* parameters [[buffer(1)]],
    device const float* gradients [[buffer(2)]], device float* first [[buffer(3)]],
    device float* second [[buffer(4)]], device float* difference [[buffer(5)]],
    device float* previous [[buffer(6)]], device const uint* metadata [[buffer(7)]],
    device const int* sort_flag [[buffer(8)]], device const uint* batch_state [[buffer(9)]],
    constant uint& batched [[buffer(10)]], uint i [[thread_position_in_grid]]
) {
    if (i >= p.count*8 || metadata[1] != 0 || sort_flag[0] != 0 || (batched && batch_state[0])) return;
    const float gradient = gradients[i];
    const float delta = p.step == 1 ? 0.f : previous[i] + gradient;
    const float m = first[i]*p.beta1 + gradient*p.complement1;
    const float d = difference[i]*p.beta2 + delta*p.complement2;
    const float update = delta*p.beta2 + gradient;
    const float v = second[i]*p.beta3 + update*update*p.complement3;
    const float denominator = sqrt(v)/p.correction3_sqrt + p.eps;
    float value = parameters[i];
    if (p.no_prox) value *= p.decay_factor;
    value += -p.step_size * (m/denominator);
    value += -p.step_size_diff * (d/denominator);
    if (!p.no_prox) value /= p.decay_factor;
    parameters[i] = value;
    first[i] = m; second[i] = v; difference[i] = d; previous[i] = -gradient;
}

kernel void training_batch_record(
    constant uint& index [[buffer(0)]], device const uint* metadata [[buffer(1)]],
    device const int* sort_flag [[buffer(2)]], device const float* loss [[buffer(3)]],
    device uint* state [[buffer(4)]], device float* losses [[buffer(5)]]
) {
    if (state[0]) return;
    if (metadata[1] || sort_flag[0]) {
        state[0] = index+1;
        return;
    }
    losses[index] = loss[0];
    if (!isfinite(loss[0])) state[0] = (index+1) | 0x80000000u;
}
