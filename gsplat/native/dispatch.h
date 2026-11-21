#pragma once

#include <cstddef>

struct Buffer {
    void* data;
    std::size_t bytes;
    int writable;
};

#if defined(__APPLE__) && !defined(GSPLAT_CPU_ONLY)
void run_metal(
    const char* source, const char* name, unsigned count, Buffer* buffers, std::size_t size
);
#endif
