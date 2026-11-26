// Full-precision parameter transforms, MSE/clamp backward and Adan updates.
// Adan update derived from optimizer.py, Copyright 2022 Garena Online Private
// Limited, licensed under Apache-2.0: https://www.apache.org/licenses/LICENSE-2.0
struct TrainingOptions {
    uint count, kind, step, bf16;
    float lr, beta1, beta2, beta3, eps, weight_decay;
    float step_size, step_size_diff, correction3_sqrt;
    uint no_prox;
    float complement1, complement2, complement3, decay_factor;
    uint clamp_mask;
};

kernel void training_transform(
    constant TrainingOptions& p [[buffer(0)]],
    device const float* parameters [[buffer(1)]],
    device const float* bound [[buffer(2)]],
    device float* means [[buffer(3)]], device float* shape [[buffer(4)]],
    device float* rotation [[buffer(5)]], device float* colors [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.count) return;
    const uint n = p.count, dimensions = p.kind ? 2 : 3;
    for (uint c = 0; c < 2; ++c) means[2*i+c] = tanh(parameters[2*i+c]);
    for (uint c = 0; c < dimensions; ++c) {
        const float value = parameters[2*n + dimensions*i+c] + bound[c];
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

kernel void training_parameter_backward(
    constant TrainingOptions& p [[buffer(0)]],
    device const float* parameters [[buffer(1)]], device const float* means [[buffer(2)]],
    device const float* bound [[buffer(3)]],
    device const float* grad_mean [[buffer(4)]], device const float* grad_shape [[buffer(5)]],
    device const float* grad_rotation [[buffer(6)]], device const float* grad_color [[buffer(7)]],
    device float* gradients [[buffer(8)]], uint i [[thread_position_in_grid]]
) {
    if (i >= p.count) return;
    const uint n = p.count, dimensions = p.kind ? 2 : 3;
    for (uint c = 0; c < 2; ++c) {
        const uint index = 2*i+c;
        gradients[index] = grad_mean[index] * (1.f - means[index]*means[index]);
    }
    for (uint c = 0; c < dimensions; ++c) {
        const uint index = dimensions*i+c;
        const float raw = parameters[2*n+index] + bound[c];
        gradients[2*n+index] = grad_shape[index] * (p.kind ? sign(raw) : 1.f);
    }
    if (p.kind) {
        const float sigmoid = 1.f / (1.f + exp(-parameters[4*n+i]));
        // PyTorch applies pi, then 2, then sigmoid backward, in this order.
        float gradient = (grad_rotation[i] * M_PI_F) * 2.f;
        gradient = gradient * (1.f - sigmoid) * sigmoid;
        gradients[4*n+i] = gradient;
    }
    for (uint c = 0; c < 3; ++c) gradients[5*n+3*i+c] = grad_color[3*i+c];
}

kernel void training_adan(
    constant TrainingOptions& p [[buffer(0)]], device float* parameters [[buffer(1)]],
    device const float* gradients [[buffer(2)]], device float* first [[buffer(3)]],
    device float* second [[buffer(4)]], device float* difference [[buffer(5)]],
    device float* previous [[buffer(6)]], device const uint* metadata [[buffer(7)]],
    device const int* sort_flag [[buffer(8)]], uint i [[thread_position_in_grid]]
) {
    if (i >= p.count*8 || metadata[1] != 0 || sort_flag[0] != 0) return;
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
