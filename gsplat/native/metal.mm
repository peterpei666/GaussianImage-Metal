#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dispatch.h"
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace {
struct MetalContext {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLLibrary> library;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipelines =
        [NSMutableDictionary new];
    std::mutex lock;

    id<MTLComputePipelineState> pipeline(const char* source, NSString* name) {
        std::lock_guard<std::mutex> guard(lock);
        if (!queue) throw std::runtime_error("No Metal compute device is available");
        NSError* error = nil;
        if (!library) {
            MTLCompileOptions* options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) {
                options.mathMode = MTLMathModeSafe;
                options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
                options.fastMathEnabled = NO;
#pragma clang diagnostic pop
            }
            library = [device newLibraryWithSource:@(source) options:options error:&error];
            if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
        }
        id<MTLComputePipelineState> result = pipelines[name];
        if (!result) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (!function) throw std::runtime_error("Metal kernel is missing");
            result = [device newComputePipelineStateWithFunction:function error:&error];
            if (!result) throw std::runtime_error(error.localizedDescription.UTF8String);
            pipelines[name] = result;
        }
        return result;
    }
};
}

void run_metal(
    const char* source, const char* name, unsigned count, Buffer* buffers, std::size_t size
) {
    @autoreleasepool {
        static MetalContext context;
        id<MTLComputePipelineState> pipeline = context.pipeline(source, @(name));
        id<MTLCommandBuffer> command = [context.queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create a Metal compute command");
        [encoder setComputePipelineState:pipeline];
        NSMutableArray<id<MTLBuffer>>* storage = [NSMutableArray arrayWithCapacity:size];
        for (std::size_t i = 0; i < size; ++i) {
            const Buffer& buffer = buffers[i];
            id<MTLBuffer> allocation = [context.device
                newBufferWithLength:buffer.bytes ? buffer.bytes : 4
                options:MTLResourceStorageModeShared];
            if (!allocation) throw std::runtime_error("Could not allocate a Metal buffer");
            if (buffer.bytes) std::memcpy(allocation.contents, buffer.data, buffer.bytes);
            [encoder setBuffer:allocation offset:0 atIndex:i];
            [storage addObject:allocation];
        }
        [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error(command.error.localizedDescription.UTF8String);
        }
        for (std::size_t i = 0; i < size; ++i) {
            if (buffers[i].writable && buffers[i].bytes) {
                std::memcpy(buffers[i].data, storage[i].contents, buffers[i].bytes);
            }
        }
    }
}
