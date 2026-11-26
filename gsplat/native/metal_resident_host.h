// Included by metal.mm so legacy and resident paths share the Metal device.
#include <memory>
#include <atomic>
#include <cstdlib>
#include <mach/mach_time.h>
#include <cmath>
#include "compat_sort.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
std::atomic<std::size_t> resident_peak_device_bytes{0};
enum ResidentBuffer : unsigned {
    Means, Shape, Rotation, Colors, Opacity, Background,
    XY, Depth, Radii, Conic, Hits, Cumulative, BlockTotals, BlockOffsets,
    Metadata, RawKeys, RawIds, SortedKeys, SortedIds, Bins, TileCounts, Cursors,
    SortFlag, Image, FinalT, FinalIdx, Partials, Heads, Next,
    GradXY, GradConic, GradColor, GradOpacity, GradShape, GradRotation, GradCov,
    GradDepth, ExtraXY, GradMean,
    TrainParameters, TrainFirst, TrainSecond, TrainDifference, TrainPrevious,
    TrainTarget, TrainLossParts, TrainLoss, TrainBounds, TrainGradient, PackedParameters,
    TileParameters, RasterMasks, TrainBatchState, TrainBatchLosses, FixedIds, FixedBatchBins, FixedBatchMetadata,
    TrainingWorkOrder,
    DenseSortXY, DenseSortRadii, DenseSortIds,
    FullCompatTargets, FullCompatRects, FullCompatOffsets, FullCompatStatus,
};

struct ResidentProfile {
    KernelProfile summary;
    double stages[24] = {};
    std::size_t submissions = 0;
    std::size_t synchronizations = 0;
    std::size_t retries = 0;
    double commit_seconds = 0, wait_seconds = 0, counter_resolve_seconds = 0;
    double profiling_setup_seconds = 0, counter_seconds = 0, gpu_span_seconds = 0;
    double commit_to_gpu_seconds = 0, gpu_to_return_seconds = 0, driver_schedule_seconds = 0;
    double counter_union_seconds = 0, counter_overlap_seconds = 0;
    std::size_t encoders = 0, dispatches = 0, barriers = 0, clear_bytes = 0;
    std::size_t allocated_buffers = 0, allocated_bytes = 0, profiling_mode = 0;
    std::size_t fixed_tile_id_bytes = 0;
    std::size_t backward_work_order_bytes = 0;
};

double metal_host_seconds() {
    static const double scale = [] { mach_timebase_info_data_t t; mach_timebase_info(&t);
        return double(t.numer) / double(t.denom) * 1e-9; }();
    return mach_absolute_time() * scale;
}

class ResidentCommands {
    MetalContext& context;
    ResidentProfile* profile;
    unsigned mode = 0;
    bool spin_wait = false;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    std::vector<id<MTLCommandBuffer>> commands;
    std::vector<unsigned> stage_ids;
    std::vector<std::pair<id<MTLBuffer>, unsigned char>> clears;
    id<MTLCounterSampleBuffer> timestamps;
    std::vector<unsigned> sample_stages;
    MTLTimestamp cpu_before = 0, gpu_before = 0;
    double commit_time = 0;

    void commit() {
        commit_time = metal_host_seconds();
        auto start = Clock::now();
        [command commit];
        profile->commit_seconds += seconds_since(start);
    }

    void begin(unsigned stage) {
        if (!command || mode == 1) {
            command = [context.queue commandBuffer];
            command.label = @"GaussianImage";
            commands.push_back(command);
            stage_ids.push_back(stage);
        }
        if (!clears.empty()) {
            auto blit = [command blitCommandEncoder];
            for (const auto& item : clears) {
                [blit fillBuffer:item.first range:NSMakeRange(0, item.first.length) value:item.second];
                profile->clear_bytes += item.first.length;
            }
            [blit endEncoding];
            clears.clear();
        }
        if (mode == 2) {
            const NSUInteger index = sample_stages.size()*2;
            if (index+1 >= timestamps.sampleCount) throw std::runtime_error("Too many profiling passes");
            auto pass = [MTLComputePassDescriptor computePassDescriptor];
            pass.sampleBufferAttachments[0].sampleBuffer = timestamps;
            pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = index;
            pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = index+1;
            encoder = [command computeCommandEncoderWithDescriptor:pass];
            sample_stages.push_back(stage);
        } else encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create resident command encoder");
        ++profile->encoders;
    }

public:
    ResidentCommands(MetalContext& context, ResidentProfile& profile, bool detailed, bool spin_wait = false)
        : context(context), profile(&profile), spin_wait(spin_wait) {
        mode = detailed ? 1 : 0;
        const char* requested = std::getenv("GSPLAT_METAL_PROFILE_MODE");
        if (detailed && requested) {
            if (!std::strcmp(requested, "production")) mode = 0;
            else if (!std::strcmp(requested, "counters")) mode = 2;
            else if (!std::strcmp(requested, "passes")) mode = 3;
            else if (std::strcmp(requested, "split")) throw std::invalid_argument("Unknown Metal profiling mode");
        }
        profile.profiling_mode = mode;
        if (mode == 2) {
            auto start = Clock::now();
            if (![context.device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
                throw std::runtime_error("GPU does not support pass timestamp sampling");
            id<MTLCounterSet> counter = nil;
            for (id<MTLCounterSet> value in context.device.counterSets)
                if ([value.name isEqual:MTLCommonCounterSetTimestamp]) counter = value;
            if (!counter) throw std::runtime_error("GPU timestamp counter is unavailable");
            auto descriptor = [MTLCounterSampleBufferDescriptor new];
            descriptor.counterSet = counter; descriptor.sampleCount = 2048;
            descriptor.storageMode = MTLStorageModeShared;
            NSError* error = nil;
            timestamps = [context.device newCounterSampleBufferWithDescriptor:descriptor error:&error];
            if (!timestamps) throw std::runtime_error(error.localizedDescription.UTF8String);
            [context.device sampleTimestamps:&cpu_before gpuTimestamp:&gpu_before];
            profile.profiling_setup_seconds += seconds_since(start);
        }
    }

    void clear(id<MTLBuffer> buffer, unsigned char value = 0) {
        clears.emplace_back(buffer, value);
    }

    id<MTLComputeCommandEncoder> stage(unsigned stage) {
        if (encoder && mode) {
            [encoder endEncoding];
            if (mode == 1) commit();
            encoder = nil;
        }
        if (!encoder) begin(stage);
        else { [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; ++profile->barriers; }
        return encoder;
    }

    void finish() {
        [encoder endEncoding];
        commit();
        auto wait_start = Clock::now();
        if (spin_wait) {
            // Bound active waiting when other GPU users delay this submission.
            const double deadline = metal_host_seconds()+0.002;
            while (command.status < MTLCommandBufferStatusCompleted && metal_host_seconds() < deadline) {}
        }
        [command waitUntilCompleted];
        profile->wait_seconds += seconds_since(wait_start);
        const double returned = metal_host_seconds();
        ++profile->synchronizations;
        profile->submissions += commands.size();
        for (std::size_t i = 0; i < commands.size(); ++i) {
            auto buffer = commands[i];
            if (buffer.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(buffer.error.localizedDescription.UTF8String);
            }
            const double elapsed = buffer.GPUEndTime - buffer.GPUStartTime;
            profile->summary.gpu_seconds += elapsed;
            // Metal's kernelStart/EndTime measure CPU kernel/driver scheduling,
            // not execution time of a GPU shader kernel.
            profile->driver_schedule_seconds += buffer.kernelEndTime-buffer.kernelStartTime;
            if (mode == 1) profile->stages[stage_ids[i]] += elapsed;
        }
        profile->gpu_span_seconds += commands.back().GPUEndTime-commands.front().GPUStartTime;
        if (commands.size() == 1) profile->commit_to_gpu_seconds += command.GPUStartTime-commit_time;
        profile->gpu_to_return_seconds += returned-commands.back().GPUEndTime;
        if (mode == 2) {
            auto start = Clock::now();
            MTLTimestamp cpu_after, gpu_after;
            [context.device sampleTimestamps:&cpu_after gpuTimestamp:&gpu_after];
            if (gpu_after <= gpu_before) throw std::runtime_error("Invalid GPU clock calibration");
            // sampleTimestamps reports CPU nanoseconds (unlike mach_absolute_time).
            const double scale = double(cpu_after-cpu_before)/double(gpu_after-gpu_before)*1e-9;
            NSData* data = [timestamps resolveCounterRange:NSMakeRange(0, sample_stages.size()*2)];
            if (data.length != sample_stages.size()*2*sizeof(MTLCounterResultTimestamp))
                throw std::runtime_error("Could not resolve GPU timestamps");
            auto values = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            std::vector<std::pair<uint64_t, uint64_t>> intervals;
            double sampled_seconds = 0, union_seconds = 0;
            for (std::size_t i = 0; i < sample_stages.size(); ++i) {
                auto a = values[2*i].timestamp, b = values[2*i+1].timestamp;
                if (a == MTLCounterErrorValue || b == MTLCounterErrorValue || b < a)
                    throw std::runtime_error("Invalid GPU pass timestamp");
                const double elapsed = (b-a)*scale;
                profile->stages[sample_stages[i]] += elapsed;
                profile->counter_seconds += elapsed;
                sampled_seconds += elapsed;
                intervals.emplace_back(a, b);
            }
            std::sort(intervals.begin(), intervals.end());
            uint64_t first = intervals.front().first, last = intervals.front().second;
            for (const auto& interval : intervals) {
                if (interval.first > last) {
                    union_seconds += (last-first)*scale;
                    first = interval.first;
                }
                last = std::max(last, interval.second);
            }
            union_seconds += (last-first)*scale;
            profile->counter_union_seconds += union_seconds;
            profile->counter_overlap_seconds += sampled_seconds-union_seconds;
            if (profile->counter_union_seconds > profile->summary.gpu_seconds*1.2 + 5e-6)
                throw std::runtime_error("GPU timestamp union exceeds command duration; invalid clock calibration");
            profile->counter_resolve_seconds += seconds_since(start);
        }
    }
};

std::size_t resident_idle_cache_budget() {
    static const std::size_t limit = std::max<std::size_t>(64*1024*1024,
        std::min<std::size_t>(512*1024*1024,
            metal_context().device.recommendedMaxWorkingSetSize / 32));
    return limit;
}

struct InferenceImagePool {
    std::mutex lock;
    std::vector<id<MTLBuffer>> available;
    std::size_t bytes = 0;

    id<MTLBuffer> take(std::size_t length) {
        std::lock_guard<std::mutex> guard(lock);
        for (auto it = available.begin(); it != available.end(); ++it) {
            if ((*it).length == length) {
                id<MTLBuffer> image = *it;
                bytes -= image.length;
                available.erase(it);
                return image;
            }
        }
        return nil;
    }

    void put(id<MTLBuffer> image) {
        std::lock_guard<std::mutex> guard(lock);
        // Retain reusable full-resolution outputs as well as small images.
        // Only released tensors enter this pool, so retained CPU outputs remain
        // independent. Bound idle storage by the device working-set budget.
        const auto limit = resident_idle_cache_budget();
        if (image.length > limit) return;
        while (!available.empty() && (available.size() >= 8 || bytes+image.length > limit)) {
            bytes -= available.front().length;
            available.erase(available.begin());
        }
        available.push_back(image);
        bytes += image.length;
    }
};

InferenceImagePool& inference_image_pool() {
    static InferenceImagePool pool;
    return pool;
}

void cpu_vector_tanh(const float* input, float* output, unsigned count, void* function) {
#if defined(__aarch64__)
    using VectorFunction = float32x4_t (*)(float32x4_t);
    auto tanh_vector = reinterpret_cast<VectorFunction>(function);
    unsigned i = 0;
    for (; i+4 <= count; i += 4) vst1q_f32(output+i, tanh_vector(vld1q_f32(input+i)));
    if (i < count) {
        float tail[4] = {};
        std::memcpy(tail, input+i, (count-i)*4);
        vst1q_f32(tail, tanh_vector(vld1q_f32(tail)));
        std::memcpy(output+i, tail, (count-i)*4);
    }
#else
    for (unsigned i = 0; i < count; ++i) output[i] = std::tanh(input[i]);
#endif
}

struct ResidentSession {
    std::mutex lock;
    std::string source;
    unsigned n = 0, kind = 0, capacity = 0, intersections = 0, metal_options = 0;
    RasterShape raster = {};
    BufferPool pool;
    ResidentProfile profile;
    bool ready = false, raster_cached = false, direct_bins = false;
    bool fixed_training_bins = false;
    bool backward_bf16 = false;
    bool unit_opacity = false;
    std::size_t uploaded_unit_opacity_bytes = 0;
    bool means_cache_valid = false, shape_cache_valid = false, rotation_cache_valid = false;
    bool rotation_cache_pending = false;
    std::vector<float> means_snapshot, shape_snapshot, bound_snapshot, rotation_snapshot;
    bool dense_sort_valid = false;
    unsigned dense_sort_intersections = 0;
    std::vector<CompatTilePair> compat_pairs;
    bool full_compat_ready = false;
    bool prefer_general = false;
    std::unordered_map<unsigned, NSMutableDictionary<NSString*, id<MTLComputePipelineState>>*> local_pipelines;

    MetalContext& context() { return metal_context(); }
    unsigned tiles() const { return raster.tiles_x * ((raster.height + 15) / 16); }

    id<MTLBuffer> buffer(ResidentBuffer slot, std::size_t bytes) {
        auto start = Clock::now();
        if (slot == Image && (pool.buffers.size() <= Image || !pool.buffers[Image])) {
            const auto length = (std::max<std::size_t>(bytes, 4)+4095) & ~std::size_t(4095);
            auto reused = inference_image_pool().take(length);
            if (reused) {
                if (pool.buffers.size() <= Image) pool.buffers.resize(Image+1);
                pool.buffers[Image] = reused;
            }
        }
        const bool allocates = pool.buffers.size() <= slot || !pool.buffers[slot] ||
            pool.buffers[slot].length < std::max<std::size_t>(bytes, 4);
        auto result = pool.get(context().device, slot, bytes);
        if (allocates) { ++profile.allocated_buffers; profile.allocated_bytes += result.length; }
        profile.summary.allocation_seconds += seconds_since(start);
        return result;
    }

    void upload(ResidentBuffer slot, const Buffer& input) {
        if (slot == Means) means_cache_valid = false;
        if (slot == Shape) shape_cache_valid = false;
        if (slot == Rotation) { rotation_cache_valid = false; rotation_cache_pending = false; }
        auto allocation = buffer(slot, input.bytes);
        auto start = Clock::now();
        bool copies = input.bytes && allocation.contents != input.data;
        if (slot == Opacity) {
            // Check the current input even when a caller edits it through a
            // NumPy or .data alias. Only known all-one prefixes can be reused.
            unit_opacity = input.bytes == std::size_t(n)*sizeof(float);
            const auto* values = static_cast<const float*>(input.data);
            unsigned i = 0;
#if defined(__aarch64__)
            if (unit_opacity) {
                uint32x4_t equal = vdupq_n_u32(~0u);
                for (; i+4 <= n; i += 4)
                    equal = vandq_u32(equal, vceqq_f32(vld1q_f32(values+i), vdupq_n_f32(1.f)));
                unit_opacity = vminvq_u32(equal) != 0u;
            }
#endif
            for (; unit_opacity && i < n; ++i) unit_opacity = values[i] == 1.f;
            if (unit_opacity && input.bytes <= uploaded_unit_opacity_bytes) copies = false;
            uploaded_unit_opacity_bytes = unit_opacity
                ? std::max(uploaded_unit_opacity_bytes, input.bytes) : 0;
        }
        if (copies) std::memcpy(allocation.contents, input.data, input.bytes);
        profile.summary.copy_in_seconds += seconds_since(start);
        profile.summary.copy_in_bytes += copies ? input.bytes : 0;
    }

    void download(ResidentBuffer slot, const Buffer& output) {
        auto start = Clock::now();
        if (output.bytes) std::memcpy(output.data, pool.buffers[slot].contents, output.bytes);
        profile.summary.copy_out_seconds += seconds_since(start);
        profile.summary.copy_out_bytes += output.bytes;
    }

    void resources() {
        profile.summary.buffer_bytes = 0;
        for (auto resource : pool.buffers) {
            if (resource) profile.summary.buffer_bytes += resource.length;
        }
        profile.summary.device_allocated_bytes = context().device.currentAllocatedSize;
        auto peak = resident_peak_device_bytes.load(std::memory_order_relaxed);
        while (peak < profile.summary.device_allocated_bytes &&
               !resident_peak_device_bytes.compare_exchange_weak(peak, profile.summary.device_allocated_bytes,
                                                                 std::memory_order_relaxed)) {}
    }

    void allocate() {
        const std::size_t pixels = std::size_t(raster.width) * raster.height;
        buffer(XY, n * 8); buffer(Depth, n * 4); buffer(Radii, n * 4);
        buffer(Conic, n * 12); buffer(Hits, n * 4); buffer(Cumulative, n * 4);
        buffer(BlockTotals, ((n + 255) / 256) * 4);
        buffer(BlockOffsets, ((n + 255) / 256) * 4);
        buffer(Metadata, 44); buffer(SortFlag, 4);
        buffer(SortedIds, capacity * 4); buffer(PackedParameters, n * 48);
        buffer(Bins, tiles() * 8); buffer(TileCounts, tiles() * 4); buffer(Cursors, tiles() * 4);
        buffer(Image, pixels * 12);
    }

    void select(id<MTLComputeCommandEncoder> encoder, NSString* name, unsigned specialization = 0) {
        auto start = Clock::now();
        specialization |= (metal_options & 1024) ? AllRasterSplats : 0;
        specialization |= (metal_options & 2048) ? EllipticRasterBounds : 0;
        specialization |= (metal_options & 4096) ? BackwardSubgroup16 : 0;
        specialization |= (metal_options & 32768) ? RasterBallotMasks : 0;
        specialization |= (metal_options & 65536) ? ForwardSmallTiles : 0;
        specialization |= (metal_options & 131072) ? ForwardQuadCull : 0;
        specialization |= (metal_options & 262144) ? ForwardExp2 : 0;
        specialization |= (metal_options & 4194304) ? ForwardTightBins : 0;
        if (profile.profiling_mode) encoder.label = name;
        const bool fast = (metal_options & 4) || ((metal_options & 2) && [name hasPrefix:@"raster_"]);
        auto& pipelines = local_pipelines[unsigned(fast)+2*specialization];
        if (!pipelines) pipelines = [NSMutableDictionary new];
        auto pipeline = pipelines[name];
        if (!pipeline) {
            pipeline = context().pipeline(source.c_str(), name, fast, specialization);
            pipelines[name] = pipeline;
        }
        [encoder setComputePipelineState:pipeline];
        profile.summary.pipeline_seconds += seconds_since(start);
    }

    void bind(id<MTLComputeCommandEncoder> encoder, ResidentBuffer slot, unsigned argument) {
        [encoder setBuffer:pool.buffers[slot] offset:0 atIndex:argument];
    }

    void scalar(id<MTLComputeCommandEncoder> encoder, const void* value, unsigned bytes, unsigned argument) {
        [encoder setBytes:value length:bytes atIndex:argument];
    }

    void linear(id<MTLComputeCommandEncoder> encoder, unsigned count, unsigned width = 32) {
        if (count) ++profile.dispatches;
        if (count) [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }

    void indirect(id<MTLComputeCommandEncoder> encoder, unsigned record, unsigned width) {
        ++profile.dispatches;
        [encoder dispatchThreadgroupsWithIndirectBuffer:pool.buffers[Metadata]
            indirectBufferOffset:(2 + record * 3) * 4 threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }

    void clear_forward(ResidentCommands& commands) {
        commands.clear(pool.buffers[TileCounts]);
    }

    void encode_projection(ResidentCommands& commands, bool fused = false, unsigned fixed_tiles = 0,
                           unsigned keep_auxiliary = 0) {
        if (fused) {
            auto encoder = commands.stage(0);
            const unsigned dims[] = {raster.width, raster.height, 1};
            const unsigned bounds[] = {raster.tiles_x, (raster.height+15)/16, 1};
            select(encoder, @"project_pack_2d_forward", unit_opacity ? UnitOpacity : 0);
            scalar(encoder, &n, 4, 0); scalar(encoder, &kind, 4, 1);
            scalar(encoder, dims, 12, 2); scalar(encoder, bounds, 12, 3);
            unsigned index = 4;
            for (auto slot : {Means, Shape, Rotation, Colors, Opacity, XY, Depth, Radii, Conic, Hits, PackedParameters})
                bind(encoder, slot, index++);
            bind(encoder, TileCounts, 15);
            bind(encoder, Metadata, 16); bind(encoder, SortFlag, 17);
            scalar(encoder, &fixed_tiles, 4, 18); scalar(encoder, &keep_auxiliary, 4, 19);
            linear(encoder, std::max(n, tiles()), 128);
            return;
        }
        auto encoder = commands.stage(0);
        const unsigned dims[] = {raster.width, raster.height, 1};
        const unsigned bounds[] = {raster.tiles_x, (raster.height + 15) / 16, 1};
        const float clip = 0.01f;
        select(encoder, kind ? @"project_gaussians_2d_scale_rot_forward" : @"project_gaussians_2d_forward");
        scalar(encoder, &n, 4, 0);
        bind(encoder, Means, 1); bind(encoder, Shape, 2);
        unsigned base = 3;
        if (kind) bind(encoder, Rotation, base++);
        scalar(encoder, dims, 12, base++);
        scalar(encoder, bounds, 12, base++);
        scalar(encoder, &clip, 4, base++);
        for (auto slot : {XY, Depth, Radii, Conic, Hits}) bind(encoder, slot, base++);
        linear(encoder, n);
        encoder = commands.stage(13);
        select(encoder, @"pack_splat_parameters", unit_opacity ? UnitOpacity : 0);
        scalar(encoder, &n, 4, 0); bind(encoder, XY, 1); bind(encoder, Conic, 2);
        bind(encoder, Colors, 3); bind(encoder, Opacity, 4); bind(encoder, PackedParameters, 5);
        linear(encoder, n, 128);
    }

    void encode_scan(ResidentCommands& commands) {
        auto encoder = commands.stage(1);
        select(encoder, @"resident_scan_blocks");
        scalar(encoder, &n, 4, 0);
        bind(encoder, Hits, 1); bind(encoder, Cumulative, 2); bind(encoder, BlockTotals, 3);
        [encoder dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ++profile.dispatches;
        encoder = commands.stage(19);
        select(encoder, @"resident_scan_offsets");
        unsigned tile_count = tiles();
        scalar(encoder, &n, 4, 0); scalar(encoder, &capacity, 4, 1); scalar(encoder, &tile_count, 4, 2);
        bind(encoder, BlockTotals, 3); bind(encoder, BlockOffsets, 4); bind(encoder, Metadata, 5);
        linear(encoder, 1, 1);
        encoder = commands.stage(20);
        select(encoder, @"resident_scan_add");
        scalar(encoder, &n, 4, 0); bind(encoder, Cumulative, 1); bind(encoder, BlockOffsets, 2);
        linear(encoder, n);
    }

    void encode_sort(ResidentCommands& commands, unsigned direct = 0, bool compat_replay = false) {
        profile.fixed_tile_id_bytes = 0;
        auto encoder = commands.stage(14);
        const unsigned bounds[] = {raster.tiles_x, (raster.height + 15) / 16, 1};
        const unsigned tile_count = tiles();
        const unsigned tight = direct && !compat_replay && (metal_options & 8) &&
            (metal_options & 1024) && (metal_options & 4194304);
        select(encoder, @"bin2d_count");
        scalar(encoder, &n, 4, 0); bind(encoder, XY, 1); bind(encoder, Radii, 2);
        bind(encoder, Cumulative, 3); scalar(encoder, bounds, 12, 4);
        bind(encoder, Metadata, 5); bind(encoder, TileCounts, 6);
        scalar(encoder, &direct, 4, 7);
        bind(encoder, PackedParameters, 8); scalar(encoder, &tight, 4, 9);
        if (direct) linear(encoder, n);
        else indirect(encoder, 0, 32);
        encoder = commands.stage(15);
        const bool parallel_prefix = direct && std::size_t(n)*tile_count <= 0x7fffffff;
        select(encoder, direct && !parallel_prefix ? @"bin2d_prefix_parallel_wide" :
            (parallel_prefix ? @"bin2d_prefix_parallel" :
             @"bin_sort_prefix"));
        if (direct) {
            scalar(encoder, &capacity, 4, 6); bind(encoder, Metadata, 7);
            scalar(encoder, &n, 4, 8);
        }
        scalar(encoder, &tile_count, 4, 0); bind(encoder, TileCounts, 1);
        const unsigned limit = compat_replay || (metal_options & 1024) ? 0xffffffffu : 256;
        bind(encoder, Bins, 2); bind(encoder, Cursors, 3);
        scalar(encoder, &limit, 4, 4); bind(encoder, SortFlag, 5);
        if (direct) linear(encoder, 128, 128);
        else linear(encoder, 32, 32);
        if (compat_replay) return;
        encoder = commands.stage(16);
        select(encoder, @"bin2d_scatter");
        scalar(encoder, &n, 4, 0); bind(encoder, XY, 1); bind(encoder, Radii, 2);
        bind(encoder, Cumulative, 3); scalar(encoder, bounds, 12, 4);
        bind(encoder, Metadata, 5); bind(encoder, Cursors, 6); bind(encoder, SortedIds, 7);
        scalar(encoder, &direct, 4, 8);
        const bool unordered = (metal_options & 1) || (metal_options & 512) || (metal_options & 1024);
        const unsigned prune = direct && (metal_options & 8);
        bind(encoder, PackedParameters, 9); bind(encoder, SortFlag, 10);
        scalar(encoder, &prune, 4, 11);
        indirect(encoder, 0, 32);
        if (!unordered || (prune && !tight)) {
            encoder = commands.stage(17);
            select(encoder, @"bin2d_sort_tiles", unordered ? UnorderedTileIds : 0);
            scalar(encoder, &tile_count, 4, 0); bind(encoder, Bins, 1);
            bind(encoder, SortedIds, 2); bind(encoder, SortFlag, 3);
            bind(encoder, Cursors, 4); scalar(encoder, &prune, 4, 5);
            linear(encoder, tile_count*32, 128);
        }
    }

    void encode_fixed_sort(ResidentCommands& commands, unsigned prune = 1) {
        const bool wide = wide_tiles();
        profile.fixed_tile_id_bytes = wide ? 4 : 2;
        const unsigned bounds[] = {raster.tiles_x, (raster.height+15)/16, 1};
        const unsigned tile_count = tiles();
        auto encoder = commands.stage(16);
        select(encoder, wide ? @"bin2d_append_wide" : @"bin2d_append_fixed");
        scalar(encoder, &n, 4, 0); bind(encoder, Radii, 1); scalar(encoder, bounds, 12, 2);
        bind(encoder, PackedParameters, 3); bind(encoder, TileCounts, 4); bind(encoder, FixedIds, 5);
        scalar(encoder, &prune, 4, 6); linear(encoder, n, 128);
        encoder = commands.stage(17);
        const bool unordered = (metal_options & 1) || (prune && (metal_options & 512)) || (metal_options & 1024);
        select(encoder, wide ? @"bin2d_finish_wide" : @"bin2d_sort_fixed", unordered ? UnorderedTileIds : 0);
        scalar(encoder, &tile_count, 4, 0); bind(encoder, TileCounts, 1);
        bind(encoder, FixedIds, 2); bind(encoder, Bins, 3);
        bind(encoder, Metadata, 4); bind(encoder, SortFlag, 5);
        linear(encoder, tile_count*32, 128);
    }

    bool wide_tiles() const {
        if (!(metal_options & 8388608) || !(metal_options & 1024) || !(metal_options & 8) ||
            (n <= 65535 && tiles() <= 8192)) return false;
        const std::size_t bytes = std::size_t(tiles())*256*4;
        return bytes <= 128*1024*1024 && std::size_t(tiles())*256 <= 0x7fffffff;
    }

    bool supports_fixed_tiles() const {
        return ((n <= 65535 && tiles() <= 8192) || wide_tiles()) && !prefer_general;
    }

    void allocate_fixed_ids() {
        buffer(FixedIds, std::size_t(tiles())*256*(wide_tiles() ? 4 : 2));
    }

    void encode_fixed_forward(ResidentCommands& commands) {
        encode_projection(commands, true, tiles());
        encode_fixed_sort(commands);
        encode_render(commands, 1, nullptr, FixedIds);
    }

    void encode_gather(ResidentCommands& commands) {
        auto encoder = commands.stage(18);
        select(encoder, @"gather_tile_parameters");
        bind(encoder, Metadata, 0); bind(encoder, SortedIds, 1);
        bind(encoder, PackedParameters, 2); bind(encoder, TileParameters, 3);
        indirect(encoder, 1, 256);
    }

    void bind_raster(id<MTLComputeCommandEncoder> encoder) {
        scalar(encoder, &raster, sizeof(raster), 0);
        bind(encoder, SortedIds, 1); bind(encoder, Bins, 2); bind(encoder, XY, 3);
        bind(encoder, Conic, 4); bind(encoder, Colors, 5); bind(encoder, Opacity, 6);
        bind(encoder, Background, 7);
    }

    // Raster-fast sessions keep the loss arithmetic in a precise pipeline.
    bool fused_loss() const { return !(metal_options & 2) || (metal_options & 4); }

    unsigned loss_part_count() const {
        return fused_loss() ? 2*tiles() : (raster.width*raster.height+255)/256;
    }

    void encode_render(ResidentCommands& commands, unsigned outputs = 1, const unsigned* clamp_mask = nullptr, ResidentBuffer ids = SortedIds) {
        auto encoder = commands.stage(clamp_mask ? 22 : 3);
        const bool cells = !clamp_mask && !(outputs & 2) && !raster_cached && (metal_options & (1048576 | 2097152));
        unsigned variant = (unit_opacity ? UnitOpacity : 0) | (ids == FixedIds && !wide_tiles() ? NarrowTileIds : 0);
        if (clamp_mask && !(outputs & 2)) variant |= NoTrainIndices;
        if ((clamp_mask || !(outputs & 2)) && (metal_options & 128)) variant |= FastRasterExp;
        if (!clamp_mask && !(outputs & 2) && (metal_options & 128)) variant |= FusedRasterArithmetic;
        select(encoder, clamp_mask ? @"raster_sum_training_mse" :
            (raster_cached ? @"raster_sum_forward_cached" :
             (outputs & 2 ? @"raster_sum_forward_batched" :
              (cells ? ((metal_options & 2097152) ? @"raster_sum_forward_pixel" : @"raster_sum_forward_pair") :
               ((metal_options & 524288) ? @"raster_sum_forward_batch32" : @"raster_sum_forward_image")))), variant);
        if (raster_cached) bind(encoder, RasterMasks, 27);
        if (clamp_mask) {
            bind(encoder, TrainTarget, 15); bind(encoder, TrainLossParts, 16);
            scalar(encoder, clamp_mask, sizeof(*clamp_mask), 17);
        }
        scalar(encoder, &raster, sizeof(raster), 0);
        bind(encoder, ids, 1); bind(encoder, Bins, 2); bind(encoder, Metadata, 3);
        bind(encoder, Background, 7); bind(encoder, Image, 11);
        if (outputs & 2) buffer(FinalIdx, std::size_t(raster.width)*raster.height*4);
        bind(encoder, outputs & 2 ? FinalIdx : SortFlag, 13);
        if (metal_options & 8) outputs |= 4;  // Clamped, contiguous NCHW inference output.
        scalar(encoder, &outputs, sizeof(outputs), 14);
        bind(encoder, raster_cached ? TileParameters : PackedParameters, 26);
        indirect(encoder, 2, cells ? ((metal_options & 2097152) ? 256 : 128) : 64);
    }

    void forward(const Buffer* inputs, const Buffer* outputs, bool detailed, int* status) {
        profile = ResidentProfile{};
        ready = false; raster_cached = false; direct_bins = true;
        full_compat_ready = false;
        for (unsigned i = 0; i < 6; ++i) {
            if (i < 3 && inputs[i].data) prefer_general = false;
            if (i < 3 && !inputs[i].data) {
                // Rotation becomes valid only after the caller completes its
                // PyTorch activation and reaches forward successfully.
                if (i == Rotation && rotation_cache_pending) {
                    rotation_cache_valid = true;
                    rotation_cache_pending = false;
                }
                continue;
            }
            upload(ResidentBuffer(i), inputs[i]);
        }
        bool fixed = (metal_options & 64) && supports_fixed_tiles();
        for (;;) {
            allocate();
            ResidentCommands commands(context(), profile, detailed, metal_options & 16);
            auto start = Clock::now();
            if (fixed) {
                allocate_fixed_ids();
                encode_fixed_forward(commands);
            } else {
                encode_projection(commands, true);
                encode_sort(commands, 1);
                encode_render(commands);
            }
            profile.summary.encoding_seconds += seconds_since(start);
            resources();
            start = Clock::now();
            commands.finish();
            profile.summary.submit_wait_seconds += seconds_since(start);
            unsigned metadata[11];
            download(Metadata, {metadata, sizeof(metadata), 1});
            intersections = metadata[0];
            if (metadata[1] == 3) throw std::runtime_error("Intersection count exceeds int32 range");
            if (metadata[1] == 2) {
                capacity = intersections;
                ++profile.retries;
                continue;
            }
            int fallback;
            download(SortFlag, {&fallback, 4, 1});
            if (fixed && fallback) {
                if (metal_options & 1024) prefer_general = true;
                fixed = false;
                continue;
            }
            *status = fallback;
            // Only reuse the exact CPU permutation when its complete input is
            // unchanged. 2D depths are zero; XY and radii determine the ordered
            // intersection stream. Projection, binning and raster still run.
            if (fallback && (metal_options & 64) && dense_sort_valid &&
                dense_sort_intersections == intersections &&
                !std::memcmp(pool.buffers[DenseSortXY].contents, pool.buffers[XY].contents, std::size_t(n)*8) &&
                !std::memcmp(pool.buffers[DenseSortRadii].contents, pool.buffers[Radii].contents, std::size_t(n)*4)) {
                render_sorted({pool.buffers[DenseSortIds].contents, std::size_t(intersections)*4, 0}, outputs, detailed, false);
                *status = 0;
                return;
            }
            if (!fallback) {
                ready = true;
                download(Image, outputs[0]); download(XY, outputs[1]); download(Radii, outputs[2]);
            }
            return;
        }
    }

    void compat_sort_ids(unsigned workers) {
        compat_pairs.resize(intersections);
        const auto* xy = static_cast<const float*>(pool.buffers[XY].contents);
        const auto* radii = static_cast<const int*>(pool.buffers[Radii].contents);
        const auto* hits = static_cast<const int*>(pool.buffers[Hits].contents);
        auto* cumulative = static_cast<int*>(pool.buffers[Cumulative].contents);
        unsigned offset = 0;
        const int width = raster.tiles_x, height = (raster.height+15)/16;
        for (unsigned g = 0; g < n; ++g) {
            const unsigned start = offset;
            if (radii[g] > 0) {
                const float cx = xy[2*g]/16.f, cy = xy[2*g+1]/16.f, r = radii[g]/16.f;
                const int x0 = std::min(std::max(0, int(cx-r)), width);
                const int y0 = std::min(std::max(0, int(cy-r)), height);
                const int x1 = std::min(std::max(0, int(cx+r+1)), width);
                const int y1 = std::min(std::max(0, int(cy+r+1)), height);
                const unsigned area = unsigned((x1-x0)*(y1-y0));
                if (offset > intersections || area > intersections-offset || area != unsigned(hits[g]))
                    throw std::runtime_error("Compatibility sort intersection bounds mismatch");
                for (int y = y0; y < y1; ++y)
                    for (int x = x0; x < x1; ++x) compat_pairs[offset++] = {unsigned(y*width+x), g};
            }
            if (offset-start != unsigned(hits[g])) throw std::runtime_error("Compatibility sort hit count mismatch");
            cumulative[g] = int(offset);
        }
        if (offset != intersections) throw std::runtime_error("Compatibility sort intersection total mismatch");
        compat_sort(compat_pairs, workers);
        auto* sorted = static_cast<int*>(buffer(SortedIds, std::size_t(intersections)*4).contents);
        for (unsigned i = 0; i < intersections; ++i) sorted[i] = int(compat_pairs[i].gaussian);
    }

    void restore_sort_metadata() {
        auto* data = static_cast<unsigned*>(pool.buffers[Metadata].contents);
        data[1] = 0;
        data[2] = (n+31)/32; data[3] = data[4] = 1;
        data[5] = (intersections+255)/256; data[6] = data[7] = 1;
        data[8] = tiles(); data[9] = data[10] = 1;
    }

    void render_sorted(const Buffer& ids, const Buffer* outputs, bool detailed, bool remember = true) {
        const std::size_t bytes = std::size_t(intersections)*4;
        if (ids.data) {
            if (ids.bytes != bytes) throw std::invalid_argument("Sorted ID count mismatch");
            upload(SortedIds, ids);
        }
        restore_sort_metadata();
        if (remember && (metal_options & 64)) {
            // Pool buffers participate in the existing idle-session memory cap.
            auto xy = buffer(DenseSortXY, std::size_t(n)*8);
            auto radii = buffer(DenseSortRadii, std::size_t(n)*4);
            auto sorted = buffer(DenseSortIds, bytes);
            std::memcpy(xy.contents, pool.buffers[XY].contents, std::size_t(n)*8);
            std::memcpy(radii.contents, pool.buffers[Radii].contents, std::size_t(n)*4);
            std::memcpy(sorted.contents, pool.buffers[SortedIds].contents, bytes);
            dense_sort_intersections = intersections;
            dense_sort_valid = true;
        }
        ResidentCommands commands(context(), profile, detailed, metal_options & 16);
        auto start = Clock::now();
        encode_render(commands);
        profile.summary.encoding_seconds += seconds_since(start);
        resources();
        start = Clock::now();
        commands.finish();
        profile.summary.submit_wait_seconds += seconds_since(start);
        ready = true;
        download(Image, outputs[0]); download(XY, outputs[1]); download(Radii, outputs[2]);
    }

    void allocate_backward(unsigned slots, bool bf16 = false) {
        backward_bf16 = bf16;
        if (bf16) buffer(Partials, std::size_t(slots) * 28);
        if (bf16) { buffer(Heads, n * 4); buffer(Next, slots * 4); }
        buffer(GradXY, n * 8); buffer(GradConic, n * 12); buffer(GradColor, n * 12);
        buffer(GradOpacity, n * 4);
    }

    void allocate_projection_gradients() {
        buffer(GradCov, n * 12); buffer(GradDepth, n * 4);
        buffer(GradShape, n * (kind ? 8 : 12)); buffer(GradRotation, n * 4);
        buffer(GradMean, n * 8);
    }

    void clear_backward(ResidentCommands& commands) {
        // Both projection variants overwrite every active or culled gradient.
        if (backward_bf16) commands.clear(pool.buffers[Heads], 0xff);
    }

    void encode_raster_backward(ResidentCommands& commands, bool bf16 = false, unsigned training_flags = 0) {
        auto encoder = commands.stage(4);
        if (bf16) {
            select(encoder, @"raster_sum_backward_partials_bf16");
            bind_raster(encoder); bind(encoder, FinalIdx, 12); bind(encoder, Image, 13);
            bind(encoder, Partials, 23); bind(encoder, Heads, 24); bind(encoder, Next, 25);
            bind(encoder, Metadata, 26);
            // The histogram has bin ranges even if capacity is insufficient.
            indirect(encoder, 2, 256);
            encoder = commands.stage(5);
            select(encoder, @"raster_sum_backward_reduce_bf16");
            scalar(encoder, &n, 4, 0); bind(encoder, Partials, 1); bind(encoder, Heads, 2); bind(encoder, Next, 3);
            bind(encoder, GradXY, 4); bind(encoder, GradConic, 5); bind(encoder, GradColor, 6); bind(encoder, GradOpacity, 7);
            linear(encoder, n);
        } else {
            // The fallback after a dense tile keeps its general shader.
            unsigned specialization = unit_opacity ? UnitOpacity : 0;
            if (training_flags == 3) specialization |= SparseTrainingBackward;
            if (training_flags == 3 && (metal_options & 256)) specialization |= RelaxedTrainingReduction;
            if (metal_options & 128) specialization |= FastRasterExp;
            select(encoder, @"raster_sum_backward_gaussian", specialization);
            scalar(encoder, &raster, sizeof(raster), 0); scalar(encoder, &n, 4, 1);
            bind(encoder, PackedParameters, 2); bind(encoder, Radii, 3); bind(encoder, Cumulative, 4);
            bind(encoder, SortedIds, 5); bind(encoder, Bins, 6); bind(encoder, Metadata, 7);
            bind(encoder, Image, 8); bind(encoder, GradXY, 9); bind(encoder, GradConic, 10);
            bind(encoder, GradColor, 11); bind(encoder, GradOpacity, 12);
            scalar(encoder, &training_flags, 4, 13);
            if (training_flags == 3) {
                bind(encoder, TrainingWorkOrder, 14);
                profile.backward_work_order_bytes = std::size_t(n)*4;
            } else bind(encoder, Metadata, 14);
            linear(encoder, n*((metal_options & 4096) ? 16 : 32), 128);
        }
    }

    void encode_backward(ResidentCommands& commands, bool extra_xy = false) {
        encode_raster_backward(commands);
        auto encoder = commands.stage(6);
        if (extra_xy) {
            select(encoder, @"resident_add_xy");
            scalar(encoder, &n, 4, 0); bind(encoder, GradXY, 1); bind(encoder, ExtraXY, 2);
            linear(encoder, n);
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        select(encoder, kind ? @"project_gaussians_2d_scale_rot_backward" : @"project_gaussians_2d_backward");
        const unsigned dims[] = {raster.width, raster.height, 1};
        scalar(encoder, &n, 4, 0); bind(encoder, Means, 1); bind(encoder, Shape, 2);
        unsigned base = 3;
        if (kind) bind(encoder, Rotation, base++);
        scalar(encoder, dims, 12, base++); bind(encoder, Radii, base++); bind(encoder, Conic, base++);
        bind(encoder, GradXY, base++); bind(encoder, GradDepth, base++); bind(encoder, GradConic, base++);
        bind(encoder, GradCov, base++);
        bind(encoder, GradMean, base++); bind(encoder, GradShape, base++);
        if (kind) bind(encoder, GradRotation, base++);
        linear(encoder, n);
    }

    void backward(const Buffer* inputs, const Buffer* outputs, bool detailed) {
        if (!ready) throw std::runtime_error("Resident forward state is unavailable");
        profile = ResidentProfile{};
        if (inputs[0].bytes) upload(Image, inputs[0]);
        if (inputs[1].bytes) upload(ExtraXY, inputs[1]);
        allocate_backward(intersections); allocate_projection_gradients();
        ResidentCommands commands(context(), profile, detailed, metal_options & 16);
        if (!inputs[0].bytes) commands.clear(pool.buffers[Image]);
        clear_backward(commands);
        auto start = Clock::now();
        encode_backward(commands, inputs[1].bytes != 0);
        profile.summary.encoding_seconds += seconds_since(start);
        resources();
        start = Clock::now();
        commands.finish();
        profile.summary.submit_wait_seconds += seconds_since(start);
        download(GradMean, outputs[0]); download(GradShape, outputs[1]); download(GradRotation, outputs[2]);
        download(GradColor, outputs[3]); download(GradOpacity, outputs[4]);
    }

    void compact_training_bins() {
        if (!fixed_training_bins) return;
        // Diagnostic consumers use contiguous ranges and the original stable IDs.
        auto bins = static_cast<int*>(pool.buffers[Bins].contents);
        const auto ids = static_cast<const std::uint16_t*>(pool.buffers[FixedIds].contents);
        auto compact = static_cast<int*>(buffer(SortedIds, std::size_t(intersections)*4).contents);
        capacity = std::max(capacity, intersections);
        unsigned cursor = 0;
        for (unsigned tile = 0; tile < tiles(); ++tile) {
            auto range = bins+2*tile;
            const unsigned count = range[1]-range[0];
            if (!count) continue;
            std::copy_n(ids+range[0], count, compact+cursor);
            range[0] = cursor;
            cursor += count;
            range[1] = cursor;
        }
        auto metadata = static_cast<unsigned*>(pool.buffers[Metadata].contents);
        metadata[5] = (intersections+255)/256;
        metadata[6] = metadata[7] = 1;
        fixed_training_bins = false;
    }

    void download_tile_partials(const Buffer& output) {
        if (backward_bf16) { download(Partials, output); return; }
        if (output.bytes != std::size_t(intersections)*36) throw std::invalid_argument("Partial size mismatch");
        // Diagnostic-only materialization; production FP32 backward has no scratch.
        buffer(Partials, std::size_t(capacity)*36); buffer(TileParameters, std::size_t(capacity)*48);
        ResidentProfile diagnostic;
        ResidentCommands commands(context(), diagnostic, false);
        encode_gather(commands);
        auto encoder = commands.stage(4);
        select(encoder, @"raster_sum_backward_packed");
        bind_raster(encoder); bind(encoder, FinalIdx, 12); bind(encoder, Image, 13);
        bind(encoder, Partials, 23); bind(encoder, TileParameters, 26);
        [encoder dispatchThreadgroups:MTLSizeMake(tiles(), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        commands.finish();
        download(Partials, output);
    }

    void prepare_raster() {
        if (!ready) throw std::runtime_error("Prepare the renderer before caching raster data");
        prepare_full_compat();
        if (metal_options & 1024) {
            const auto* bins = static_cast<const unsigned*>(pool.buffers[Bins].contents);
            for (unsigned tile = 0; tile < tiles(); ++tile) {
                if (bins[2*tile+1]-bins[2*tile] > 256) { prefer_general = true; raster_cached = false; return; }
            }
        }
        buffer(TileParameters, std::size_t(intersections)*48);
        buffer(RasterMasks, std::size_t(tiles())*512*4);
        ResidentProfile preparation;
        ResidentCommands commands(context(), preparation, false);
        auto encoder = commands.stage(18);
        select(encoder, @"raster_prepare_cache");
        scalar(encoder, &raster, sizeof(raster), 0);
        bind(encoder, SortedIds, 1); bind(encoder, Bins, 2); bind(encoder, PackedParameters, 3);
        bind(encoder, TileParameters, 4); bind(encoder, RasterMasks, 5);
        [encoder dispatchThreadgroups:MTLSizeMake(tiles(), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        commands.finish();
        raster_cached = true;
    }

    void prepare_full_compat() {
        const bool was_dense = full_compat_ready;
        full_compat_ready = false;
        if (!was_dense && !*static_cast<const int*>(pool.buffers[SortFlag].contents)) return;
        // Freeze the CPU comparison-sort tie permutation as per-intersection
        // destinations. Each batch frame still projects, counts and bins; a
        // validated GPU scatter reconstructs the exact IDs without CPU work.
        auto* targets = static_cast<unsigned*>(buffer(FullCompatTargets, std::size_t(intersections)*4).contents);
        auto* rects = static_cast<unsigned*>(buffer(FullCompatRects, std::size_t(n)*16).contents);
        auto* offsets = static_cast<unsigned*>(buffer(FullCompatOffsets, std::size_t(n)*4).contents);
        buffer(FullCompatStatus, 4);
        const auto* xy = static_cast<const float*>(pool.buffers[XY].contents);
        const auto* radii = static_cast<const int*>(pool.buffers[Radii].contents);
        const auto* hits = static_cast<const int*>(pool.buffers[Hits].contents);
        const auto* ids = static_cast<const int*>(pool.buffers[SortedIds].contents);
        const auto* bins = static_cast<const unsigned*>(pool.buffers[Bins].contents);
        unsigned total = 0;
        const unsigned width = raster.tiles_x, height = (raster.height+15)/16;
        for (unsigned g = 0; g < n; ++g) {
            offsets[g] = total;
            auto* r = rects+4*g;
            r[0] = r[1] = r[2] = r[3] = 0;
            if (radii[g] > 0) {
                const float cx = xy[2*g]/16.f, cy = xy[2*g+1]/16.f, radius = radii[g]/16.f;
                r[0] = std::min(std::max(0, int(cx-radius)), int(width));
                r[1] = std::min(std::max(0, int(cy-radius)), int(height));
                r[2] = std::min(std::max(0, int(cx+radius+1)), int(width));
                r[3] = std::min(std::max(0, int(cy+radius+1)), int(height));
            }
            const unsigned area = (r[2]-r[0])*(r[3]-r[1]);
            if (area != unsigned(hits[g]) || total > intersections || area > intersections-total)
                throw std::runtime_error("Dense batch preparation hit count mismatch");
            total += area;
        }
        if (total != intersections) throw std::runtime_error("Dense batch preparation count mismatch");
        std::fill_n(targets, intersections, 0xffffffffu);
        for (unsigned tile = 0; tile < tiles(); ++tile) {
            const unsigned x = tile%width, y = tile/width;
            if (bins[2*tile] > bins[2*tile+1] || bins[2*tile+1] > intersections)
                throw std::runtime_error("Dense batch preparation invalid tile range");
            for (unsigned i = bins[2*tile]; i < bins[2*tile+1]; ++i) {
                const unsigned g = unsigned(ids[i]);
                if (g >= n) throw std::runtime_error("Dense batch preparation invalid Gaussian ID");
                const auto* r = rects+4*g;
                if (x < r[0] || x >= r[2] || y < r[1] || y >= r[3])
                    throw std::runtime_error("Dense batch preparation invalid tile membership");
                const unsigned index = offsets[g]+(y-r[1])*(r[2]-r[0])+x-r[0];
                if (targets[index] != 0xffffffffu)
                    throw std::runtime_error("Dense batch preparation duplicate intersection");
                targets[index] = i;
            }
        }
        if (std::find(targets, targets+intersections, 0xffffffffu) != targets+intersections)
            throw std::runtime_error("Dense batch preparation missing intersection");
        full_compat_ready = true;
    }

    void encode_full_compat(ResidentCommands& commands) {
        auto encoder = commands.stage(17);
        select(encoder, @"bin2d_compat_scatter");
        scalar(encoder, &n, 4, 0);
        const unsigned bounds[] = {raster.tiles_x, (raster.height+15)/16, 1};
        scalar(encoder, bounds, 12, 1);
        bind(encoder, XY, 2); bind(encoder, Radii, 3); bind(encoder, FullCompatRects, 4);
        bind(encoder, FullCompatOffsets, 5); bind(encoder, FullCompatTargets, 6);
        bind(encoder, SortedIds, 7); bind(encoder, Metadata, 8); bind(encoder, FullCompatStatus, 9);
        scalar(encoder, &intersections, 4, 10);
        linear(encoder, n, 128);
    }

    void full_redraw(unsigned repeats, bool detailed) {
        if (!ready || !repeats) throw std::invalid_argument("A prepared scene and positive frame count are required");
        const bool dense = full_compat_ready;
        if (!dense && *static_cast<const int*>(pool.buffers[SortFlag].contents))
            throw std::runtime_error("Prepare the dense compatibility permutation before GPU batching");
        const bool previous_cache = raster_cached;
        const bool fixed = supports_fixed_tiles() && !dense;
        profile = ResidentProfile{};
        if (dense) *static_cast<unsigned*>(pool.buffers[FullCompatStatus].contents) = 0;
        if (fixed) {
            allocate_fixed_ids();
            buffer(FixedBatchBins, std::size_t(tiles())*8);
            buffer(FixedBatchMetadata, 44);
        }
        // The prepared draw still needs compact ranges and its indirect args.
        const auto swap_batch_scratch = [&] {
            if (fixed) {
                std::swap(pool.buffers[Bins], pool.buffers[FixedBatchBins]);
                std::swap(pool.buffers[Metadata], pool.buffers[FixedBatchMetadata]);
            }
        };
        raster_cached = false;
        swap_batch_scratch();
        try {
            ResidentCommands commands(context(), profile, detailed, metal_options & 16);
            auto start = Clock::now();
            for (unsigned i = 0; i < repeats; ++i) {
                if (fixed) {
                    encode_fixed_forward(commands);
                } else {
                    encode_projection(commands, true);
                    encode_sort(commands, 1, dense);
                    if (dense) encode_full_compat(commands);
                    encode_render(commands);
                }
            }
            profile.summary.encoding_seconds += seconds_since(start);
            resources();
            start = Clock::now();
            commands.finish();
            profile.summary.submit_wait_seconds += seconds_since(start);
            unsigned metadata[2];
            download(Metadata, {metadata, sizeof(metadata), 1});
            const int fallback = *static_cast<const int*>(pool.buffers[SortFlag].contents);
            if (metadata[1] || (!dense && fallback) ||
                (dense && *static_cast<const unsigned*>(pool.buffers[FullCompatStatus].contents)))
                throw std::runtime_error("Full GPU batch exceeded its validated tile capacity or changed tile geometry");
            intersections = metadata[0];
        } catch (...) {
            swap_batch_scratch();
            ready = false;
            raster_cached = false;
            throw;
        }
        swap_batch_scratch();
        raster_cached = previous_cache;
    }

    void redraw(const Buffer& output, unsigned repeats, bool detailed) {
        if (!ready) throw std::runtime_error("Prepare the renderer before drawing");
        profile = ResidentProfile{};
        if (repeats) {
            ResidentCommands commands(context(), profile, detailed, metal_options & 16);
            auto start = Clock::now();
            for (unsigned i = 0; i < repeats; ++i) encode_render(commands);
            profile.summary.encoding_seconds += seconds_since(start);
            resources();
            start = Clock::now();
            commands.finish();
            profile.summary.submit_wait_seconds += seconds_since(start);
        }
        if (output.bytes) download(Image, output);
    }
};

thread_local std::unique_ptr<ResidentSession> cached_resident;

template<class Function>
const char* resident_api(Function function) {
    try {
        @autoreleasepool { function(); }
        return nullptr;
    } catch (const std::exception& error) {
        static thread_local std::string message;
        message = error.what();
        return message.c_str();
    }
}
}

// The resident host and Metal source share the dense-deferral status protocol.
// Reject mixed source/library benchmarking instead of using stale metadata.
extern "C" unsigned gi_resident_protocol_version() { return 3; }

extern "C" const char* gi_resident_create(
    const char* source, unsigned n, unsigned width, unsigned height, unsigned kind, unsigned options, void** result
) {
    return resident_api([&] {
        std::unique_ptr<ResidentSession> session = std::move(cached_resident);
        if (!session) session = std::make_unique<ResidentSession>();
        if (session->kind != kind) {
            session->shape_cache_valid = session->rotation_cache_valid = false;
        }
        if (session->n != n || session->raster.width != width || session->raster.height != height)
            session->dense_sort_valid = false;
        if (session->n != n || session->raster.width != width || session->raster.height != height ||
            session->metal_options != options || session->kind != kind) session->prefer_general = false;
        session->source = source;
        session->full_compat_ready = false;
        session->n = n; session->kind = kind; session->metal_options = options;
        session->raster = {width, height, 16, 16, (width + 15) / 16, 3, 1, 0, 0};
        session->capacity = std::max(1024u, n * 4);
        if (session->pool.buffers.size() > SortedIds && session->pool.buffers[SortedIds]) {
            session->capacity = std::max(session->capacity,
                unsigned(session->pool.buffers[SortedIds].length / 4));
        }
        auto pipeline = session->context().pipeline(source, @"raster_sum_backward_partials");
        if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < 256) {
            throw std::runtime_error("Resident Metal rendering requires 32-wide SIMD groups");
        }
        *result = session.release();
    });
}

extern "C" void gi_resident_release(void* handle) {
    std::unique_ptr<ResidentSession> session(static_cast<ResidentSession*>(handle));
    std::size_t bytes = session->compat_pairs.capacity()*sizeof(CompatTilePair);
    for (auto buffer : session->pool.buffers) if (buffer) bytes += buffer.length;
    if (bytes <= resident_idle_cache_budget()) cached_resident = std::move(session);
}

extern "C" const char* gi_resident_forward(
    void* handle, const Buffer* inputs, const Buffer* outputs, int detailed, int* status
) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.forward(inputs, outputs, detailed != 0, status);
    });
}

extern "C" void gi_cpu_tanh(const float* input, float* output, unsigned count, void* function) {
    cpu_vector_tanh(input, output, count, function);
}

extern "C" const char* gi_resident_activate(void* handle, const Buffer* inputs, void* function, void** rotation_output) {
    return resident_api([&] {
        auto& s = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(s.lock);
        const unsigned dimensions = s.kind ? 2 : 3;
        *rotation_output = nullptr;
        s.rotation_cache_pending = false;
        if (s.metal_options & 32) {
            s.means_cache_valid = s.shape_cache_valid = s.rotation_cache_valid = false;
        }
        if (s.kind && inputs[3].data) {
            if (inputs[3].bytes != s.n*4) throw std::invalid_argument("Invalid rotation input");
            if (!s.rotation_cache_valid || s.rotation_snapshot.size() != s.n ||
                std::memcmp(s.rotation_snapshot.data(), inputs[3].data, inputs[3].bytes)) {
                s.rotation_cache_valid = false;
                s.prefer_general = false;
                const auto* raw = static_cast<const float*>(inputs[3].data);
                s.rotation_snapshot.assign(raw, raw+s.n);
                *rotation_output = s.buffer(Rotation, s.n*4).contents;
                s.rotation_cache_pending = true;
            }
        }
        const bool per_gaussian_bound = inputs[2].bytes == std::size_t(s.n)*dimensions*4;
        if (!function || inputs[0].bytes != s.n*8 || inputs[1].bytes != s.n*dimensions*4 ||
            (inputs[2].bytes != dimensions*4 && !per_gaussian_bound))
            throw std::invalid_argument("Invalid activation inputs");
        const std::size_t bound_count = inputs[2].bytes/4;
        auto* means = static_cast<float*>(s.buffer(Means, s.n*8).contents);
        auto* shape = static_cast<float*>(s.buffer(Shape, s.n*dimensions*4).contents);
        const auto* raw_means = static_cast<const float*>(inputs[0].data);
        if (!s.means_cache_valid || s.means_snapshot.size() != s.n*2 ||
            std::memcmp(s.means_snapshot.data(), raw_means, inputs[0].bytes)) {
            s.prefer_general = false;
            cpu_vector_tanh(raw_means, means, s.n*2, function);
            s.means_snapshot.assign(raw_means, raw_means+s.n*2);
            s.means_cache_valid = true;
        }
        const auto* raw = static_cast<const float*>(inputs[1].data);
        const auto* bound = static_cast<const float*>(inputs[2].data);
        if (s.shape_cache_valid && s.shape_snapshot.size() == s.n*dimensions &&
            s.bound_snapshot.size() == bound_count &&
            !std::memcmp(s.shape_snapshot.data(), raw, inputs[1].bytes) &&
            !std::memcmp(s.bound_snapshot.data(), bound, inputs[2].bytes)) return;
        unsigned i = 0;
#if defined(__aarch64__)
        if (per_gaussian_bound) {
            for (; i+4 <= s.n*dimensions; i += 4) {
                const float32x4_t value = vaddq_f32(vld1q_f32(raw+i), vld1q_f32(bound+i));
                vst1q_f32(shape+i, s.kind ? vabsq_f32(value) : value);
            }
        } else if (s.kind) {
            const float32x4_t bias = {bound[0], bound[1], bound[0], bound[1]};
            for (; i+4 <= s.n*2; i += 4)
                vst1q_f32(shape+i, vabsq_f32(vaddq_f32(vld1q_f32(raw+i), bias)));
        } else {
            const float32x4_t bias0 = {bound[0], bound[1], bound[2], bound[0]};
            const float32x4_t bias1 = {bound[1], bound[2], bound[0], bound[1]};
            const float32x4_t bias2 = {bound[2], bound[0], bound[1], bound[2]};
            for (; i+12 <= s.n*3; i += 12) {
                vst1q_f32(shape+i, vaddq_f32(vld1q_f32(raw+i), bias0));
                vst1q_f32(shape+i+4, vaddq_f32(vld1q_f32(raw+i+4), bias1));
                vst1q_f32(shape+i+8, vaddq_f32(vld1q_f32(raw+i+8), bias2));
            }
        }
#endif
        for (; i < s.n*dimensions; ++i) {
            const float value = raw[i]+bound[per_gaussian_bound ? i : i%dimensions];
            shape[i] = s.kind ? std::abs(value) : value;
        }
        s.prefer_general = false;
        s.shape_snapshot.assign(raw, raw+s.n*dimensions);
        s.bound_snapshot.assign(bound, bound+bound_count);
        s.shape_cache_valid = true;
    });
}

extern "C" const char* gi_resident_input(void* handle, unsigned slot, std::size_t bytes, void** data) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        if (slot == Means) session.means_cache_valid = false;
        if (slot == Shape) session.shape_cache_valid = false;
        if (slot == Rotation) { session.rotation_cache_valid = false; session.rotation_cache_pending = false; }
        if (slot != Means && slot != Shape && slot != Rotation) throw std::invalid_argument("Invalid shared input slot");
        *data = session.buffer(ResidentBuffer(slot), bytes).contents;
    });
}

// Transfer the completed inference image to a tensor-owned allocation. A later
// cached session receives a fresh Image buffer, so existing tensors stay valid.
struct ResidentImage {
    id<MTLBuffer> buffer;
    ~ResidentImage() { inference_image_pool().put(buffer); }
};

extern "C" const char* gi_resident_take_image(void* handle, void** allocation, void** data) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        if (!session.ready || !(session.metal_options & 8) || !session.pool.buffers[Image])
            throw std::runtime_error("A completed planar inference image is required");
        auto image = std::make_unique<ResidentImage>();
        image->buffer = session.pool.buffers[Image];
        *data = image->buffer.contents;
        session.pool.buffers[Image] = nil;
        *allocation = image.release();
    });
}

extern "C" void gi_resident_image_release(void* allocation) {
    @autoreleasepool { delete static_cast<ResidentImage*>(allocation); }
}

extern "C" const char* gi_resident_intersections(void* handle, const Buffer* outputs) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        const std::size_t count = session.intersections;
        if (outputs[0].bytes != count*8 || outputs[1].bytes != count*4)
            throw std::invalid_argument("Intersection output size mismatch");
        if (session.direct_bins) {
            auto* hits = static_cast<const int*>(session.pool.buffers[Hits].contents);
            auto* cumulative = static_cast<int*>(session.pool.buffers[Cumulative].contents);
            int total = 0;
            for (unsigned i = 0; i < session.n; ++i) cumulative[i] = (total += hits[i]);
        }
        // The dense fallback already waited for projection and scan. Read
        // shared geometry in place and write torch.sort's exact input order.
        unsigned bounds[] = {session.raster.tiles_x, (session.raster.height+15)/16, 1};
        auto& slots = session.pool.buffers;
        Buffer args[] = {{&session.n, 4, 0}, {slots[XY].contents, session.n*8, 0},
            {slots[Depth].contents, session.n*4, 0}, {slots[Radii].contents, session.n*4, 0},
            {slots[Cumulative].contents, session.n*4, 0}, {bounds, sizeof(bounds), 0},
            {&session.intersections, 4, 0}, outputs[0], outputs[1]};
        if (const char* error = gi_run(nullptr, "map_gaussian_to_intersects", session.n, args, 9))
            throw std::runtime_error(error);
    });
}

extern "C" const char* gi_resident_compat_probe(const Buffer* keys, const Buffer* output, unsigned workers) {
    return resident_api([&] {
        if (keys->bytes != output->bytes || keys->bytes % 4)
            throw std::invalid_argument("Compatibility probe expects matching int32 buffers");
        const std::size_t count = keys->bytes/4;
        std::vector<CompatTilePair> pairs(count);
        const auto* values = static_cast<const unsigned*>(keys->data);
        for (unsigned i = 0; i < count; ++i) pairs[i] = {values[i], i};
        compat_sort(pairs, workers);
        auto* indices = static_cast<unsigned*>(output->data);
        for (unsigned i = 0; i < count; ++i) indices[i] = pairs[i].gaussian;
    });
}

extern "C" const char* gi_resident_compat_sort(void* handle, unsigned workers) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.compat_sort_ids(workers);
    });
}

extern "C" const char* gi_resident_render_sorted(
    void* handle, const Buffer* ids, const Buffer* outputs, int detailed
) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.render_sorted(ids[0], outputs, detailed != 0);
    });
}

extern "C" const char* gi_resident_backward(
    void* handle, const Buffer* inputs, const Buffer* outputs, int detailed
) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.backward(inputs, outputs, detailed != 0);
    });
}

extern "C" const char* gi_resident_prepare_raster(void* handle) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.prepare_raster();
    });
}

extern "C" const char* gi_resident_full_batch_info(void* handle, unsigned* compat) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        *compat = session.full_compat_ready ? 1u : 0u;
    });
}

extern "C" const char* gi_resident_redraw(void* handle, const Buffer* output, unsigned repeats, int detailed) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.redraw(output[0], repeats, detailed != 0);
    });
}

extern "C" const char* gi_resident_full_redraw(void* handle, unsigned repeats, int detailed) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.full_redraw(repeats, detailed != 0);
    });
}

extern "C" void gi_resident_profile(void* handle, ResidentProfile* profile, unsigned* intersections) {
    auto& session = *static_cast<ResidentSession*>(handle);
    *profile = session.profile;
    *intersections = session.intersections;
}

extern "C" const char* gi_resident_supported(const char* source, int* supported) {
    return resident_api([&] {
        auto pipeline = metal_context().pipeline(source, @"raster_sum_backward_partials");
        *supported = pipeline.threadExecutionWidth == 32 && pipeline.maxTotalThreadsPerThreadgroup >= 256;
    });
}
