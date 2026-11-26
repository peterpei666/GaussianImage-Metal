#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dispatch.h"
#include <cstring>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <algorithm>
#include <vector>
#include <unordered_map>

namespace {
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct RasterShape {
    unsigned width, height, block_width, block_height, tiles_x, channels, mode;
    float time, visibility_threshold;
};

// Each synchronous caller owns its scratch storage. Resources cannot be reused
// by another thread while its command buffer is executing.
struct BufferPool {
    std::vector<id<MTLBuffer>> buffers;

    id<MTLBuffer> get(id<MTLDevice> device, std::size_t slot, std::size_t bytes) {
        if (buffers.size() <= slot) buffers.resize(slot + 1);
        const std::size_t capacity = (std::max<std::size_t>(bytes, 4) + 4095) & ~std::size_t(4095);
        if (!buffers[slot] || buffers[slot].length < capacity) {
            buffers[slot] = [device newBufferWithLength:capacity options:MTLResourceStorageModeShared];
        }
        if (!buffers[slot]) throw std::runtime_error("Could not allocate a Metal buffer");
        return buffers[slot];
    }
};

enum MetalShaderVariant : unsigned {
    UnitOpacity = 1,
    SparseTrainingBackward = 2,
    NarrowTileIds = 4,
    NoTrainIndices = 8,
    FastRasterExp = 16,
    FusedRasterArithmetic = 32,
    RelaxedTrainingReduction = 64,
    UnorderedTileIds = 128,
    AllRasterSplats = 256,
    EllipticRasterBounds = 512,
    BackwardSubgroup16 = 1024,
    RasterBallotMasks = 8192,
    ForwardSmallTiles = 16384,
    ForwardQuadCull = 32768,
    ForwardExp2 = 65536,
    ForwardTightBins = 131072,
};

struct MetalContext {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> libraries[3] = {nil, nil, nil};
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines =
        [NSMutableDictionary new];
    std::mutex lock;

    id<MTLComputePipelineState> pipeline(const char* source, NSString* name, bool fast = false, unsigned specialization = 0) {
        std::lock_guard<std::mutex> guard(lock);
        if (!queue) throw std::runtime_error("No Metal compute device is available");
        NSError* error = nil;
        const bool fusedRaster = specialization & FusedRasterArithmetic;
        auto& library = libraries[fast ? 1 : (fusedRaster ? 2 : 0)];
        if (!library) {
            MTLCompileOptions* options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) {
                options.mathMode = fast ? MTLMathModeFast : MTLMathModeSafe;
                options.mathFloatingPointFunctions = fast ? MTLMathFloatingPointFunctionsFast : MTLMathFloatingPointFunctionsPrecise;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = fast;
#pragma clang diagnostic pop
            }
            NSString* text = @(source);
            if (fast || fusedRaster) text = [text stringByReplacingOccurrencesOfString:@"#pragma clang fp contract(off)"
                withString:@"#pragma clang fp contract(on)"];
            library = [device newLibraryWithSource:text options:options error:&error];
            if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        }
        NSString* key = [NSString stringWithFormat:@"%u:%u:%@", unsigned(fast), specialization, name];
        id<MTLComputePipelineState> result = pipelines[key];
        if (!result) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (function.functionConstantsDictionary.count) {
                auto values = [MTLFunctionConstantValues new];
                const bool enabled = true;
                if (specialization & UnitOpacity) [values setConstantValue:&enabled type:MTLDataTypeBool atIndex:0];
                if (specialization & SparseTrainingBackward) [values setConstantValue:&enabled type:MTLDataTypeBool atIndex:1];
                if (specialization & NarrowTileIds) [values setConstantValue:&enabled type:MTLDataTypeBool atIndex:2];
                if (specialization & NoTrainIndices) [values setConstantValue:&enabled type:MTLDataTypeBool atIndex:3];
                if (function.functionConstantsDictionary[@"fast_raster_exp"]) {
                    const bool fastExp = specialization & FastRasterExp;
                    [values setConstantValue:&fastExp type:MTLDataTypeBool atIndex:4];
                }
                if (function.functionConstantsDictionary[@"relaxed_training_reduction"]) {
                    const bool relaxed = specialization & RelaxedTrainingReduction;
                    [values setConstantValue:&relaxed type:MTLDataTypeBool atIndex:5];
                }
                if (function.functionConstantsDictionary[@"unordered_tile_ids"]) {
                    const bool unordered = specialization & UnorderedTileIds;
                    [values setConstantValue:&unordered type:MTLDataTypeBool atIndex:6];
                }
                for (auto constant : {std::pair<NSString*, unsigned>{@"all_raster_splats", AllRasterSplats},
                        {@"elliptic_raster_bounds", EllipticRasterBounds}, {@"backward_subgroup16", BackwardSubgroup16},
                        {@"raster_ballot_masks", RasterBallotMasks},
                        {@"forward_small_tiles", ForwardSmallTiles}, {@"forward_quad_cull", ForwardQuadCull},
                        {@"forward_exp2", ForwardExp2}, {@"forward_tight_bins", ForwardTightBins}}) {
                    if (function.functionConstantsDictionary[constant.first]) {
                        const bool value = specialization & constant.second;
                        const NSUInteger index = 7+__builtin_ctz(constant.second/AllRasterSplats);
                        [values setConstantValue:&value type:MTLDataTypeBool atIndex:index];
                    }
                }
                function = [library newFunctionWithName:name constantValues:values error:&error];
            }
            if (!function) throw std::runtime_error(error ? error.localizedDescription.UTF8String : "Metal kernel is missing");
            result = [device newComputePipelineStateWithFunction:function error:&error];
            if (!result) throw std::runtime_error(error.localizedDescription.UTF8String);
            pipelines[key] = result;
        }
        return result;
    }
};

MetalContext& metal_context() {
    static MetalContext context;
    return context;
}
}

void run_metal(
    const char* source, const char* name, unsigned count, Buffer* buffers, std::size_t size,
    KernelProfile* profile
) {
    @autoreleasepool {
        MetalContext& context = metal_context();
        static thread_local BufferPool pool;
        auto start = profile ? Clock::now() : Clock::time_point{};
        const bool raster_sort = std::strcmp(name, "bin_and_sort_raster") == 0;
        const bool sorting = raster_sort || std::strcmp(name, "bin_and_sort") == 0;
        const bool is_forward = std::strcmp(name, "raster_forward") == 0;
        const bool is_backward = std::strcmp(name, "raster_backward") == 0;
        const RasterShape* shape = (is_forward || is_backward)
            ? static_cast<const RasterShape*>(buffers[0].data) : nullptr;
        bool tiled_rgb = shape && shape->channels == 3 && shape->mode <= 1 &&
            shape->block_width == 16 && shape->block_height == 16;
        bool tiled_sum = tiled_rgb && shape->mode == 1;
        bool overwrite_outputs = tiled_rgb && (is_forward || tiled_sum);
        NSString* kernel_name = sorting ? @"map_gaussian_to_intersects" : @(name);
        if (tiled_rgb) {
            kernel_name = is_forward ? @"raster_rgb_forward_tiled" :
                (tiled_sum ? @"raster_sum_backward_partials" : @"raster_rgb_backward_tiled");
        }
        id<MTLComputePipelineState> pipeline = context.pipeline(source, kernel_name);
        if (tiled_rgb && (pipeline.threadExecutionWidth != 32 ||
                          pipeline.maxTotalThreadsPerThreadgroup < 256)) {
            tiled_rgb = false;
            tiled_sum = false;
            overwrite_outputs = false;
            pipeline = context.pipeline(source, @(name));
        }
        id<MTLComputePipelineState> reduce = tiled_sum && is_backward
            ? context.pipeline(source, @"raster_sum_backward_reduce") : nil;
        const bool sh_forward = std::strcmp(name, "compute_sh_forward") == 0;
        const bool sh_full_backward = std::strcmp(name, "compute_sh_backward") == 0 &&
            *static_cast<unsigned*>(buffers[1].data) == *static_cast<unsigned*>(buffers[2].data) &&
            *static_cast<unsigned*>(buffers[1].data) <= 4;
        overwrite_outputs |= sh_forward || sh_full_backward;
        if (profile) {
            profile->pipeline_seconds = seconds_since(start);
            start = Clock::now();
        }
        id<MTLCommandBuffer> command = [context.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create a Metal compute command");
        [encoder setComputePipelineState:pipeline];
        NSMutableArray<id<MTLBuffer>>* storage = [NSMutableArray arrayWithCapacity:size];
        if (profile) profile->encoding_seconds += seconds_since(start);
        for (std::size_t i = 0; i < size; ++i) {
            if (profile) start = Clock::now();
            const Buffer& buffer = buffers[i];
            id<MTLBuffer> allocation = pool.get(context.device, i, buffer.bytes);
            if (!allocation) throw std::runtime_error("Could not allocate a Metal buffer");
            // Scatter fills both sorted arrays and prefix fills every bin.
            const bool upload = !(overwrite_outputs && buffer.writable) && !(sorting && i >= 10 && i <= 12);
            if (profile) {
                profile->allocation_seconds += seconds_since(start);
                profile->buffer_bytes += std::max<std::size_t>(buffer.bytes, 4);
                if (upload) profile->copy_in_bytes += buffer.bytes;
                start = Clock::now();
            }
            if (buffer.bytes && upload) {
                std::memcpy(allocation.contents, buffer.data, buffer.bytes);
            }
            if (profile) {
                profile->copy_in_seconds += seconds_since(start);
                start = Clock::now();
            }
            [encoder setBuffer:allocation offset:0 atIndex:i];
            [storage addObject:allocation];
            if (profile) profile->encoding_seconds += seconds_since(start);
        }
        if (profile) {
            profile->device_allocated_bytes = context.device.currentAllocatedSize;
            start = Clock::now();
        }
        if (sorting) {
            const unsigned* bounds = static_cast<const unsigned*>(buffers[5].data);
            const unsigned tiles = bounds[0] * bounds[1];
            const unsigned intersections = *static_cast<const unsigned*>(buffers[6].data);
            id<MTLBuffer> counts = pool.get(context.device, 23, tiles * 4);
            id<MTLBuffer> cursors = pool.get(context.device, 24, tiles * 4);
            std::memset(counts.contents, 0, tiles * 4);
            [encoder setBuffer:storage[8] offset:0 atIndex:7];
            [encoder setBuffer:storage[9] offset:0 atIndex:8];
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

            id<MTLComputePipelineState> histogram = context.pipeline(source, @"bin_sort_histogram");
            [encoder setComputePipelineState:histogram];
            [encoder setBytes:&intersections length:4 atIndex:0];
            [encoder setBuffer:storage[8] offset:0 atIndex:1];
            [encoder setBuffer:counts offset:0 atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(intersections, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

            auto prefix = context.pipeline(source, @"bin_sort_prefix");
            [encoder setComputePipelineState:prefix];
            [encoder setBytes:&tiles length:4 atIndex:0];
            [encoder setBuffer:counts offset:0 atIndex:1];
            [encoder setBuffer:storage[12] offset:0 atIndex:2];
            [encoder setBuffer:cursors offset:0 atIndex:3];
            [encoder setBuffer:storage[7] offset:0 atIndex:4];
            [encoder setBuffer:storage[13] offset:0 atIndex:5];
            [encoder dispatchThreads:MTLSizeMake(prefix.threadExecutionWidth, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(prefix.threadExecutionWidth, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [encoder setComputePipelineState:context.pipeline(source, @"bin_sort_scatter")];
            [encoder setBytes:&intersections length:4 atIndex:0];
            [encoder setBuffer:storage[8] offset:0 atIndex:1];
            [encoder setBuffer:storage[9] offset:0 atIndex:2];
            [encoder setBuffer:cursors offset:0 atIndex:3];
            [encoder setBuffer:storage[10] offset:0 atIndex:4];
            [encoder setBuffer:storage[11] offset:0 atIndex:5];
            [encoder dispatchThreads:MTLSizeMake(intersections, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [encoder setComputePipelineState:context.pipeline(source, @"bin_sort_tiles")];
            [encoder setBuffer:storage[12] offset:0 atIndex:0];
            [encoder setBuffer:storage[10] offset:0 atIndex:1];
            [encoder setBuffer:storage[11] offset:0 atIndex:2];
            [encoder setBuffer:storage[13] offset:0 atIndex:3];
            [encoder setBuffer:storage[7] offset:0 atIndex:4];
            const unsigned check_visibility = raster_sort && size == 16;
            [encoder setBytes:&check_visibility length:4 atIndex:5];
            [encoder setBuffer:storage[1] offset:0 atIndex:6];
            [encoder setBuffer:storage[check_visibility ? 14 : 1] offset:0 atIndex:7];
            [encoder setBuffer:storage[check_visibility ? 15 : 1] offset:0 atIndex:8];
            [encoder setBuffer:storage[5] offset:0 atIndex:9];
            [encoder dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (profile) {
                profile->buffer_bytes += tiles * 8;
                profile->device_allocated_bytes = context.device.currentAllocatedSize;
            }
        } else if (tiled_sum && is_backward) {
            const unsigned gaussian_count = unsigned(buffers[3].bytes / (sizeof(float) * 2));
            const std::size_t intersections = buffers[1].bytes / sizeof(int);
            id<MTLBuffer> partials = pool.get(context.device, 23, intersections * 36);
            id<MTLBuffer> heads = pool.get(context.device, 24, gaussian_count * 4);
            id<MTLBuffer> next = pool.get(context.device, 25, intersections * 4);
            if (!partials || !heads || !next) throw std::runtime_error("Could not allocate gradient reduction buffers");
            std::memset(heads.contents, 0xff, gaussian_count * 4);
            [encoder setBuffer:partials offset:0 atIndex:23];
            [encoder setBuffer:heads offset:0 atIndex:24];
            [encoder setBuffer:next offset:0 atIndex:25];
            if (profile) {
                profile->buffer_bytes += intersections * 40 + gaussian_count * 4;
                profile->device_allocated_bytes = context.device.currentAllocatedSize;
            }
            const unsigned tiles = shape->tiles_x * ((shape->height + 15) / 16);
            [encoder dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [encoder setComputePipelineState:reduce];
            [encoder setBytes:&gaussian_count length:sizeof(gaussian_count) atIndex:0];
            [encoder setBuffer:partials offset:0 atIndex:1];
            [encoder setBuffer:heads offset:0 atIndex:2];
            [encoder setBuffer:next offset:0 atIndex:3];
            for (unsigned i = 0; i < 4; ++i) {
                [encoder setBuffer:storage[15 + i] offset:0 atIndex:4 + i];
            }
            [encoder dispatchThreads:MTLSizeMake(gaussian_count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(reduce.threadExecutionWidth, 1, 1)];
        } else if (tiled_rgb) {
            const unsigned tiles = shape->tiles_x * ((shape->height + 15) / 16);
            [encoder dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Collective scan kernels require one complete 128-thread group.
            const bool prefix = std::strcmp(name, "bin2d_prefix_parallel") == 0 ||
                                std::strcmp(name, "bin2d_prefix_parallel_wide") == 0;
            [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(prefix ? 128 : pipeline.threadExecutionWidth, 1, 1)];
        }
        [encoder endEncoding];
        if (profile) {
            profile->encoding_seconds += seconds_since(start);
            start = Clock::now();
        }
        [command commit];
        [command waitUntilCompleted];
        if (profile) {
            profile->submit_wait_seconds = seconds_since(start);
            profile->gpu_seconds = command.GPUEndTime - command.GPUStartTime;
        }
        if (command.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(command.error.localizedDescription.UTF8String);
        }
        if (profile) start = Clock::now();
        const bool cpu_sort = raster_sort && *static_cast<int*>(storage[13].contents) != 0;
        for (std::size_t i = 0; i < size; ++i) {
            // A fallback needs unsorted keys/IDs. An ordinary draw only
            // needs sorted IDs. Both paths also consume bins and status.
            if (raster_sort && i >= 8 && i <= 11 &&
                !(cpu_sort ? i == 8 || i == 9 : i == 11)) continue;
            if (buffers[i].writable && buffers[i].bytes) {
                std::memcpy(buffers[i].data, storage[i].contents, buffers[i].bytes);
                if (profile) profile->copy_out_bytes += buffers[i].bytes;
            }
        }
        if (profile) profile->copy_out_seconds = seconds_since(start);
    }
}

#include "metal_resident_host.h"
#include "metal_training_host.h"
#include "metal_diagnostics_host.h"
