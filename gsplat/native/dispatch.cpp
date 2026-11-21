#include "dispatch.h"


#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "platform.inc"

namespace {
thread_local bool profiling_enabled = false;
thread_local KernelProfile last_profile;

#include "projection.inc"
#include "raster.inc"

template<class T>
decltype(auto) argument(const Buffer& buffer) {
    if constexpr (std::is_pointer_v<T>) {
        return static_cast<T>(buffer.data);
    } else {
        using Value = std::remove_reference_t<T>;
        return *static_cast<Value*>(buffer.data);
    }
}

template<class... Args, std::size_t... Indices>
void run_cpu(
    void (*kernel)(Args...), unsigned count, Buffer* buffers, std::size_t size,
    std::index_sequence<Indices...>
) {
    if (size != sizeof...(Indices)) throw std::invalid_argument("Kernel argument count mismatch");
    using Arguments = std::tuple<Args...>;
    for (unsigned i = 0; i < count; ++i) {
        kernel(argument<std::tuple_element_t<Indices, Arguments>>(buffers[Indices])..., i);
    }
}

template<class... Args>
void run_cpu(void (*kernel)(Args...), unsigned count, Buffer* buffers, std::size_t size) {
    run_cpu(kernel, count, buffers, size, std::make_index_sequence<sizeof...(Args) - 1>{});
}
}

extern "C" void gi_set_profiling(int enabled) {
    profiling_enabled = enabled != 0;
}

extern "C" void gi_get_profile(KernelProfile* profile) {
    *profile = last_profile;
}

extern "C" const char* gi_run(
    const char* source, const char* name, unsigned count, Buffer* buffers, std::size_t size
) {
    try {
        if (count == 0) return nullptr;
        if (source) {
#if defined(__APPLE__) && !defined(GSPLAT_CPU_ONLY)
            if (profiling_enabled) last_profile = KernelProfile{};
            run_metal(source, name, count, buffers, size,
                      profiling_enabled ? &last_profile : nullptr);
            return nullptr;
#else
            throw std::runtime_error("Metal is available only on macOS");
#endif
        }
#define ENTRY(kernel) if (std::strcmp(name, #kernel) == 0) { \
    run_cpu(kernel, count, buffers, size); \
    return nullptr; \
}
#include "kernel_registry.inc"
#undef ENTRY
        throw std::invalid_argument(std::string("Unknown kernel: ") + name);
    } catch (const std::exception& error) {
        static thread_local std::string message;
        message = error.what();
        return message.c_str();
    }
}
