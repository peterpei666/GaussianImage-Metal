// Included by metal.mm so legacy and resident paths share the Metal device.
#include <memory>

namespace {
enum ResidentBuffer : unsigned {
    Means, Shape, Rotation, Colors, Opacity, Background,
    XY, Depth, Radii, Conic, Hits, Cumulative, BlockTotals, BlockOffsets,
    Metadata, RawKeys, RawIds, SortedKeys, SortedIds, Bins, TileCounts, Cursors,
    SortFlag, Image, FinalT, FinalIdx, Partials, Heads, Next,
    GradXY, GradConic, GradColor, GradOpacity, GradShape, GradRotation, GradCov,
    GradDepth, ExtraXY, GradMean,
    TrainParameters, TrainFirst, TrainSecond, TrainDifference, TrainPrevious,
    TrainTarget, TrainLossParts, TrainLoss, TrainBounds, TrainGradient, PackedParameters,
    TileParameters,
};

struct ResidentProfile {
    KernelProfile summary;
    double stages[24] = {};
    std::size_t submissions = 0;
    std::size_t synchronizations = 0;
    std::size_t retries = 0;
};

class ResidentCommands {
    MetalContext& context;
    ResidentProfile* profile;
    bool detailed;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    std::vector<id<MTLCommandBuffer>> commands;
    std::vector<unsigned> stage_ids;
    std::vector<std::pair<id<MTLBuffer>, unsigned char>> clears;

    void begin(unsigned stage) {
        command = [context.queue commandBuffer];
        if (!clears.empty()) {
            auto blit = [command blitCommandEncoder];
            for (const auto& item : clears) {
                [blit fillBuffer:item.first range:NSMakeRange(0, item.first.length) value:item.second];
            }
            [blit endEncoding];
            clears.clear();
        }
        encoder = [command computeCommandEncoder];
        if (!encoder) throw std::runtime_error("Could not create resident command encoder");
        commands.push_back(command);
        stage_ids.push_back(stage);
    }

public:
    ResidentCommands(MetalContext& context, ResidentProfile& profile, bool detailed)
        : context(context), profile(&profile), detailed(detailed) {}

    void clear(id<MTLBuffer> buffer, unsigned char value = 0) {
        clears.emplace_back(buffer, value);
    }

    id<MTLComputeCommandEncoder> stage(unsigned stage) {
        if (encoder && detailed) {
            [encoder endEncoding];
            [command commit];
            encoder = nil;
        }
        if (!encoder) begin(stage);
        else [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return encoder;
    }

    void finish() {
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        ++profile->synchronizations;
        profile->submissions += commands.size();
        for (std::size_t i = 0; i < commands.size(); ++i) {
            auto buffer = commands[i];
            if (buffer.status != MTLCommandBufferStatusCompleted) {
                throw std::runtime_error(buffer.error.localizedDescription.UTF8String);
            }
            const double elapsed = buffer.GPUEndTime - buffer.GPUStartTime;
            profile->summary.gpu_seconds += elapsed;
            if (detailed) profile->stages[stage_ids[i]] += elapsed;
        }
    }
};

struct ResidentSession {
    std::mutex lock;
    std::string source;
    unsigned n = 0, kind = 0, capacity = 0, intersections = 0, metal_options = 0;
    RasterShape raster = {};
    BufferPool pool;
    ResidentProfile profile;
    bool ready = false;
    bool backward_bf16 = false;

    MetalContext& context() { return metal_context(); }
    unsigned tiles() const { return raster.tiles_x * ((raster.height + 15) / 16); }

    id<MTLBuffer> buffer(ResidentBuffer slot, std::size_t bytes) {
        auto start = Clock::now();
        auto result = pool.get(context().device, slot, bytes);
        profile.summary.allocation_seconds += seconds_since(start);
        return result;
    }

    void upload(ResidentBuffer slot, const Buffer& input) {
        auto allocation = buffer(slot, input.bytes);
        auto start = Clock::now();
        if (input.bytes) std::memcpy(allocation.contents, input.data, input.bytes);
        profile.summary.copy_in_seconds += seconds_since(start);
        profile.summary.copy_in_bytes += input.bytes;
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
    }

    void allocate() {
        const std::size_t pixels = std::size_t(raster.width) * raster.height;
        buffer(XY, n * 8); buffer(Depth, n * 4); buffer(Radii, n * 4);
        buffer(Conic, n * 12); buffer(Hits, n * 4); buffer(Cumulative, n * 4);
        buffer(BlockTotals, ((n + 255) / 256) * 4);
        buffer(BlockOffsets, ((n + 255) / 256) * 4);
        buffer(Metadata, 44); buffer(SortFlag, 4);
        buffer(RawKeys, capacity * 8); buffer(RawIds, capacity * 4);
        buffer(SortedIds, capacity * 4); buffer(PackedParameters, n * 48);
        buffer(Bins, tiles() * 8); buffer(TileCounts, tiles() * 4); buffer(Cursors, tiles() * 4);
        buffer(Image, pixels * 12); buffer(FinalT, pixels * 4); buffer(FinalIdx, pixels * 4);
    }

    void select(id<MTLComputeCommandEncoder> encoder, NSString* name) {
        auto start = Clock::now();
        const bool fast = (metal_options & 4) || ((metal_options & 2) && [name hasPrefix:@"raster_"]);
        [encoder setComputePipelineState:context().pipeline(source.c_str(), name, fast)];
        profile.summary.pipeline_seconds += seconds_since(start);
    }

    void bind(id<MTLComputeCommandEncoder> encoder, ResidentBuffer slot, unsigned argument) {
        [encoder setBuffer:pool.buffers[slot] offset:0 atIndex:argument];
    }

    void scalar(id<MTLComputeCommandEncoder> encoder, const void* value, unsigned bytes, unsigned argument) {
        [encoder setBytes:value length:bytes atIndex:argument];
    }

    void linear(id<MTLComputeCommandEncoder> encoder, unsigned count, unsigned width = 32) {
        if (count) [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }

    void indirect(id<MTLComputeCommandEncoder> encoder, unsigned record, unsigned width) {
        [encoder dispatchThreadgroupsWithIndirectBuffer:pool.buffers[Metadata]
            indirectBufferOffset:(2 + record * 3) * 4 threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
    }

    void clear_forward(ResidentCommands& commands) {
        for (auto slot : {XY, Depth, Radii, Conic, Hits, TileCounts, SortFlag}) {
            commands.clear(pool.buffers[slot]);
        }
    }

    void encode_projection(ResidentCommands& commands) {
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
        select(encoder, @"pack_splat_parameters");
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
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        select(encoder, @"resident_scan_offsets");
        unsigned tile_count = tiles();
        scalar(encoder, &n, 4, 0); scalar(encoder, &capacity, 4, 1); scalar(encoder, &tile_count, 4, 2);
        bind(encoder, BlockTotals, 3); bind(encoder, BlockOffsets, 4); bind(encoder, Metadata, 5);
        linear(encoder, 1, 1);
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        select(encoder, @"resident_scan_add");
        scalar(encoder, &n, 4, 0); bind(encoder, Cumulative, 1); bind(encoder, BlockOffsets, 2);
        linear(encoder, n);
    }

    void encode_sort(ResidentCommands& commands) {
        auto encoder = commands.stage(14);
        const unsigned bounds[] = {raster.tiles_x, (raster.height + 15) / 16, 1};
        const unsigned tile_count = tiles();
        select(encoder, @"bin2d_count");
        scalar(encoder, &n, 4, 0); bind(encoder, XY, 1); bind(encoder, Radii, 2);
        bind(encoder, Cumulative, 3); scalar(encoder, bounds, 12, 4);
        bind(encoder, Metadata, 5); bind(encoder, TileCounts, 6);
        indirect(encoder, 0, 32);
        encoder = commands.stage(15);
        select(encoder, @"bin2d_prefix");
        scalar(encoder, &tile_count, 4, 0); bind(encoder, TileCounts, 1);
        bind(encoder, Bins, 2); bind(encoder, Cursors, 3); bind(encoder, SortFlag, 4);
        linear(encoder, 32, 32);
        encoder = commands.stage(16);
        select(encoder, @"bin2d_scatter");
        scalar(encoder, &n, 4, 0); bind(encoder, XY, 1); bind(encoder, Radii, 2);
        bind(encoder, Cumulative, 3); scalar(encoder, bounds, 12, 4);
        bind(encoder, Metadata, 5); bind(encoder, Cursors, 6); bind(encoder, SortedIds, 7);
        bind(encoder, SortFlag, 8); bind(encoder, RawKeys, 9); bind(encoder, RawIds, 10);
        indirect(encoder, 0, 32);
        if (!(metal_options & 1)) {
            encoder = commands.stage(17);
            select(encoder, @"bin2d_sort_tiles");
            scalar(encoder, &tile_count, 4, 0); bind(encoder, Bins, 1);
            bind(encoder, SortedIds, 2); bind(encoder, SortFlag, 3);
            linear(encoder, tile_count*32, 128);
        }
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

    void encode_render(ResidentCommands& commands, bool prepared = false) {
        auto encoder = commands.stage(3);
        select(encoder, @"raster_sum_forward_batched");
        bind_raster(encoder); bind(encoder, PackedParameters, 26);
        bind(encoder, Image, 11); bind(encoder, FinalT, 12); bind(encoder, FinalIdx, 13);
        indirect(encoder, 2, 64);
        if (prepared && intersections) return;
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        select(encoder, @"resident_empty_image");
        scalar(encoder, &raster, sizeof(raster), 0);
        bind(encoder, Metadata, 1); bind(encoder, Background, 2); bind(encoder, Image, 3);
        linear(encoder, raster.width * raster.height);
    }

    void forward(const Buffer* inputs, const Buffer* outputs, bool detailed, int* status) {
        profile = ResidentProfile{};
        ready = false;
        for (unsigned i = 0; i < 6; ++i) upload(ResidentBuffer(i), inputs[i]);
        for (;;) {
            allocate();
            ResidentCommands commands(context(), profile, detailed);
            clear_forward(commands);
            auto start = Clock::now();
            encode_projection(commands); encode_scan(commands); encode_sort(commands); encode_render(commands);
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
            *status = fallback;
            if (!fallback) {
                ready = true;
                download(Image, outputs[0]); download(XY, outputs[1]); download(Radii, outputs[2]);
            }
            return;
        }
    }

    void render_sorted(const Buffer& ids, const Buffer* outputs, bool detailed) {
        if (ids.bytes != intersections * 4) throw std::invalid_argument("Sorted ID count mismatch");
        upload(SortedIds, ids);
        ResidentCommands commands(context(), profile, detailed);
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
        buffer(GradOpacity, n * 4); buffer(GradCov, n * 12); buffer(GradDepth, n * 4);
        buffer(GradShape, n * (kind ? 8 : 12)); buffer(GradRotation, n * 4);
        buffer(GradMean, n * 8);
    }

    void clear_backward(ResidentCommands& commands) {
        // Projections can cull a Gaussian before writing its gradients.
        for (auto slot : {GradCov, GradDepth, GradShape, GradRotation, GradMean}) {
            commands.clear(pool.buffers[slot]);
        }
        if (backward_bf16) commands.clear(pool.buffers[Heads], 0xff);
    }

    void encode_backward(ResidentCommands& commands, bool extra_xy = false, bool bf16 = false) {
        auto encoder = commands.stage(4);
        if (bf16) {
            select(encoder, @"raster_sum_backward_partials_bf16");
            bind_raster(encoder); bind(encoder, FinalIdx, 12); bind(encoder, Image, 13);
            bind(encoder, Partials, 23); bind(encoder, Heads, 24); bind(encoder, Next, 25);
            [encoder dispatchThreadgroups:MTLSizeMake(tiles(), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            encoder = commands.stage(5);
            select(encoder, @"raster_sum_backward_reduce_bf16");
            scalar(encoder, &n, 4, 0); bind(encoder, Partials, 1); bind(encoder, Heads, 2); bind(encoder, Next, 3);
            bind(encoder, GradXY, 4); bind(encoder, GradConic, 5); bind(encoder, GradColor, 6); bind(encoder, GradOpacity, 7);
            linear(encoder, n);
        } else {
            select(encoder, @"raster_sum_backward_gaussian");
            scalar(encoder, &raster, sizeof(raster), 0); scalar(encoder, &n, 4, 1);
            bind(encoder, PackedParameters, 2); bind(encoder, Radii, 3); bind(encoder, Cumulative, 4);
            bind(encoder, SortedIds, 5); bind(encoder, Bins, 6); bind(encoder, Metadata, 7);
            bind(encoder, Image, 8); bind(encoder, GradXY, 9); bind(encoder, GradConic, 10);
            bind(encoder, GradColor, 11); bind(encoder, GradOpacity, 12);
            linear(encoder, n*32, 128);
        }
        encoder = commands.stage(6);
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
        allocate_backward(intersections);
        ResidentCommands commands(context(), profile, detailed);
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

    void redraw(const Buffer& output, unsigned repeats, bool detailed) {
        if (!ready) throw std::runtime_error("Prepare the renderer before drawing");
        profile = ResidentProfile{};
        if (repeats) {
            ResidentCommands commands(context(), profile, detailed);
            auto start = Clock::now();
            for (unsigned i = 0; i < repeats; ++i) encode_render(commands, true);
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

extern "C" const char* gi_resident_create(
    const char* source, unsigned n, unsigned width, unsigned height, unsigned kind, unsigned options, void** result
) {
    return resident_api([&] {
        std::unique_ptr<ResidentSession> session = std::move(cached_resident);
        if (!session) session = std::make_unique<ResidentSession>();
        session->source = source;
        session->n = n; session->kind = kind; session->metal_options = options;
        session->raster = {width, height, 16, 16, (width + 15) / 16, 3, 1, 0, 0};
        session->capacity = std::max(1024u, n * 4);
        if (session->pool.buffers.size() > RawKeys && session->pool.buffers[RawKeys]) {
            session->capacity = std::max(session->capacity,
                unsigned(session->pool.buffers[RawKeys].length / 8));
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
    std::size_t bytes = 0;
    for (auto buffer : session->pool.buffers) if (buffer) bytes += buffer.length;
    if (bytes <= 64 * 1024 * 1024) cached_resident = std::move(session);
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

extern "C" const char* gi_resident_intersections(void* handle, const Buffer* outputs) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.download(RawKeys, outputs[0]); session.download(RawIds, outputs[1]);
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

extern "C" const char* gi_resident_redraw(void* handle, const Buffer* output, unsigned repeats, int detailed) {
    return resident_api([&] {
        auto& session = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.redraw(output[0], repeats, detailed != 0);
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
