#ifdef __METAL_VERSION__
#include <metal_stdlib>
// Match the C++ backend's separate rounding for highly anisotropic Gaussians.
#pragma clang fp contract(off)
using namespace metal;
using matrix2 = float2x2;
using matrix3 = float3x3;
#define KERNEL kernel
#define DEVICE device
#define LOCAL thread
#define PARAM constant
#define CONSTANT constant
#define BUFFER(index) [[buffer(index)]]
#define GRID_INDEX [[thread_position_in_grid]]

inline float reciprocal_sqrt(float x) { return 1.f / sqrt(x); }
inline int float_bits(float x) { return as_type<int>(x); }

inline void add_gradient(device float* value, float delta) {
    device atomic_uint* bits = reinterpret_cast<device atomic_uint*>(value);
    uint old = atomic_load_explicit(bits, memory_order_relaxed);
    while (!atomic_compare_exchange_weak_explicit(
        bits, &old, as_type<uint>(as_type<float>(old) + delta),
        memory_order_relaxed, memory_order_relaxed)) {}
}
#else
#include "glm/glm.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

using float2 = glm::vec2;
using float3 = glm::vec3;
using float4 = glm::vec4;
using packed_float3 = glm::vec3;
using uint2 = glm::uvec2;
using int2 = glm::ivec2;
using matrix2 = glm::mat2;
using matrix3 = glm::mat3;
using std::min;
using std::max;
using std::sqrt;
using std::exp;
using std::pow;
using std::log;
using std::ceil;
using std::sin;
using std::cos;

#define KERNEL
#define DEVICE
#define LOCAL
#define PARAM const
#define CONSTANT constexpr
#define BUFFER(index)
#define GRID_INDEX

static_assert(sizeof(float2) == 8 && sizeof(float3) == 12 && sizeof(float4) == 16);
inline float reciprocal_sqrt(float x) { return 1.f / sqrt(x); }
inline int float_bits(float x) {
    int bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}
inline void add_gradient(float* value, float delta) { *value += delta; }
#endif

struct Dimensions {
    unsigned x, y, z;
};

CONSTANT int BLOCK_X = 16;
CONSTANT int BLOCK_Y = 16;
