// GPU-side intersection sizing keeps projected geometry off the host.
kernel void resident_scan_blocks(
    constant uint& count [[buffer(0)]],
    device const int* hits [[buffer(1)]],
    device int* cumulative [[buffer(2)]],
    device uint* totals [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint values[256];
    const uint i = group * 256 + tid;
    values[tid] = i < count ? uint(hits[i]) : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 1; stride < 256; stride <<= 1) {
        const uint previous = tid >= stride ? values[tid - stride] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        values[tid] += previous;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i < count) cumulative[i] = int(values[tid]);
    if (tid == 255) totals[group] = values[tid];
}

kernel void resident_scan_offsets(
    constant uint& count [[buffer(0)]],
    constant uint& capacity [[buffer(1)]],
    constant uint& tiles [[buffer(2)]],
    device const uint* totals [[buffer(3)]],
    device uint* offsets [[buffer(4)]],
    device uint* metadata [[buffer(5)]]
) {
    ulong total = 0;
    for (uint block = 0; block < (count + 255) / 256; ++block) {
        offsets[block] = uint(total);
        total += totals[block];
    }
    metadata[0] = uint(total);
    metadata[1] = total > 0x7fffffffu ? 3 : (total > capacity ? 2 : 0);
    const bool valid = metadata[1] == 0;
    // Three indirect argument records, each laid out as uint3.
    metadata[2] = valid ? (count + 31) / 32 : 0;
    metadata[3] = 1;
    metadata[4] = 1;
    metadata[5] = valid ? (uint(total) + 255) / 256 : 0;
    metadata[6] = 1;
    metadata[7] = 1;
    metadata[8] = valid ? tiles : 0;
    metadata[9] = 1;
    metadata[10] = 1;
}

kernel void resident_scan_add(
    constant uint& count [[buffer(0)]],
    device int* cumulative [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) cumulative[i] += int(offsets[i / 256]);
}

kernel void resident_add_xy(
    constant uint& count [[buffer(0)]],
    device float2* gradient [[buffer(1)]],
    device const float2* extra [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < count) gradient[i] += extra[i];
}

// The Python reference returns the background when there are no intersections.
kernel void resident_empty_image(
    constant RasterParams& p [[buffer(0)]],
    device const uint* metadata [[buffer(1)]],
    device const packed_float3* background [[buffer(2)]],
    device packed_float3* image [[buffer(3)]],
    uint pixel [[thread_position_in_grid]]
) {
    if (pixel < p.width * p.height && metadata[0] == 0) image[pixel] = background[0];
}
// Diagnostic-only streaming traffic; never dispatched by rendering/training.
kernel void profile_memory_stream(device uint4* values [[buffer(0)]],
    constant uint& count [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < count) values[i] = values[i] * uint4(1664525u) + uint4(i+1013904223u);
}
