#pragma once

#include <cstddef>

struct Buffer {
    void* data;
    std::size_t bytes;
    int writable;
};

struct KernelProfile {
    double pipeline_seconds = 0;
    double allocation_seconds = 0;
    double copy_in_seconds = 0;
    double encoding_seconds = 0;
    double submit_wait_seconds = 0;
    double copy_out_seconds = 0;
    double gpu_seconds = 0;
    std::size_t buffer_bytes = 0;
    std::size_t copy_in_bytes = 0;
    std::size_t copy_out_bytes = 0;
    std::size_t device_allocated_bytes = 0;
};

extern "C" const char* gi_run(
    const char* source, const char* name, unsigned count, Buffer* buffers, std::size_t size
);

#if defined(__APPLE__) && !defined(GSPLAT_CPU_ONLY)
void run_metal(
    const char* source, const char* name, unsigned count, Buffer* buffers, std::size_t size,
    KernelProfile* profile
);
#endif
