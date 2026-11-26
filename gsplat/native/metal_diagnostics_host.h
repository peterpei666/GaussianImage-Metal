// Read-only diagnostics and opt-in Xcode GPU capture; never used by training.
extern "C" const char* gi_metal_diagnostics(void* handle, const char** output) {
    return resident_api([&] {
        auto& context = metal_context();
        auto device = context.device;
        NSMutableDictionary* result = [NSMutableDictionary new];
        result[@"device"] = device.name;
        result[@"unified_memory"] = @(device.hasUnifiedMemory);
        result[@"recommended_working_set_bytes"] = @(device.recommendedMaxWorkingSetSize);
        result[@"max_threadgroup_memory_bytes"] = @(device.maxThreadgroupMemoryLength);
        result[@"thermal_state"] = @([NSProcessInfo processInfo].thermalState);
        result[@"low_power_mode"] = @([NSProcessInfo processInfo].lowPowerModeEnabled);
        NSMutableArray* sets = [NSMutableArray new];
        for (id<MTLCounterSet> set in device.counterSets) {
            NSMutableArray* counters = [NSMutableArray new];
            for (id<MTLCounter> counter in set.counters) [counters addObject:counter.name];
            [sets addObject:@{@"name":set.name, @"counters":counters}];
        }
        result[@"counter_sets"] = sets;
        result[@"stage_sampling"] = @([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]);
        result[@"dispatch_sampling"] = @([device supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]);
        NSMutableArray* pipelines = [NSMutableArray new];
        {
            std::lock_guard<std::mutex> guard(context.lock);
            for (NSString* name in context.pipelines) {
                auto pipeline = context.pipelines[name];
                [pipelines addObject:@{@"name":name, @"simd_width":@(pipeline.threadExecutionWidth),
                    @"max_threads":@(pipeline.maxTotalThreadsPerThreadgroup),
                    @"static_threadgroup_bytes":@(pipeline.staticThreadgroupMemoryLength)}];
            }
        }
        result[@"pipelines"] = pipelines;
        if (handle) {
            auto& s = *static_cast<ResidentSession*>(handle);
            std::lock_guard<std::mutex> guard(s.lock);
            result[@"intersections"] = @(s.intersections); result[@"capacity"] = @(s.capacity);
            NSMutableArray* resources = [NSMutableArray new];
            for (unsigned i = 0; i < s.pool.buffers.size(); ++i)
                if (s.pool.buffers[i]) [resources addObject:@{@"slot":@(i), @"bytes":@(s.pool.buffers[i].length)}];
            result[@"resources"] = resources;
        }
        NSError* error = nil;
        NSData* data = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingPrettyPrinted error:&error];
        if (!data) throw std::runtime_error(error.localizedDescription.UTF8String);
        static thread_local std::string json;
        json.assign(static_cast<const char*>(data.bytes), data.length);
        *output = json.c_str();
    });
}

extern "C" const char* gi_metal_diagnostic_buffer(void* handle, unsigned slot, Buffer* output) {
    return resident_api([&] {
        auto& s = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(s.lock);
        if (slot == Bins || slot == SortedIds) s.compact_training_bins();
        if (slot >= s.pool.buffers.size() || !s.pool.buffers[slot] || output->bytes > s.pool.buffers[slot].length)
            throw std::invalid_argument("Invalid diagnostic buffer range");
        // These readbacks are intentionally excluded from the production profile.
        if (output->bytes) std::memcpy(output->data, s.pool.buffers[slot].contents, output->bytes);
    });
}

extern "C" const char* gi_metal_capture_begin(const char* path) {
    return resident_api([&] {
        auto manager = [MTLCaptureManager sharedCaptureManager];
        if (![manager supportsDestination:MTLCaptureDestinationGPUTraceDocument])
            throw std::runtime_error("GPU trace capture unavailable; set MTL_CAPTURE_ENABLED=1 before launch");
        auto descriptor = [MTLCaptureDescriptor new];
        descriptor.captureObject = metal_context().queue;
        descriptor.destination = MTLCaptureDestinationGPUTraceDocument;
        descriptor.outputURL = [NSURL fileURLWithPath:@(path)];
        NSError* error = nil;
        if (![manager startCaptureWithDescriptor:descriptor error:&error])
            throw std::runtime_error(error.localizedDescription.UTF8String);
    });
}
extern "C" void gi_metal_capture_end() { [[MTLCaptureManager sharedCaptureManager] stopCapture]; }

extern "C" const char* gi_metal_replay(void* handle, unsigned operation, unsigned repeats,
    unsigned evict_bytes, int detailed) {
    return resident_api([&] {
        auto& s = *static_cast<ResidentSession*>(handle);
        std::lock_guard<std::mutex> guard(s.lock);
        if (!repeats || repeats > 100 || operation > 3) throw std::invalid_argument("Invalid replay request");
        s.profile = ResidentProfile{};
        if (operation <= 1) s.compact_training_bins();
        if (operation == 1) s.allocate_projection_gradients();
        id<MTLBuffer> scratch = nil;
        if (evict_bytes) {
            scratch = [s.context().device newBufferWithLength:evict_bytes options:MTLResourceStorageModePrivate];
            if (!scratch) throw std::runtime_error("Could not allocate stream buffer");
        }
        if (scratch) {
            if (repeats != 1) throw std::invalid_argument("Stream perturbation requires one target replay");
            ResidentProfile prelude;
            ResidentCommands stream(s.context(), prelude, false);
            stream.clear(scratch);
            auto encoder = stream.stage(23);
            s.select(encoder, @"profile_memory_stream");
            [encoder setBuffer:scratch offset:0 atIndex:0];
            const unsigned count = evict_bytes/16;
            s.scalar(encoder, &count, 4, 1); s.linear(encoder, count, 256);
            // Different resources permit concurrent encoders. Finish the
            // stream submission first, so it precedes the measured target.
            stream.finish();
            s.profile = ResidentProfile{};
        }
        ResidentCommands commands(s.context(), s.profile, detailed != 0);
        for (unsigned i = 0; i < repeats; ++i) {
            if (operation == 0) s.encode_render(commands);
            else if (operation == 1) s.encode_backward(commands);
            else if (operation == 2) s.encode_scan(commands);
            else {
                auto encoder = commands.stage(10);
                s.select(encoder, @"training_mse_reduce");
                const unsigned pixels = s.raster.width*s.raster.height;
                s.scalar(encoder, &pixels, 4, 0);
                s.bind(encoder, TrainLossParts, 1); s.bind(encoder, TrainLoss, 2);
                const unsigned parts = s.loss_part_count();
                s.scalar(encoder, &parts, 4, 3); s.linear(encoder, 256, 256);
            }
        }
        commands.finish();
    });
}

// Observed allocation high-water mark at resident dispatch boundaries.
extern "C" void gi_metal_memory(int reset, std::size_t* values) {
    const auto current = metal_context().device.currentAllocatedSize;
    if (reset) resident_peak_device_bytes.store(current, std::memory_order_relaxed);
    auto peak = resident_peak_device_bytes.load(std::memory_order_relaxed);
    while (peak < current && !resident_peak_device_bytes.compare_exchange_weak(peak, current, std::memory_order_relaxed)) {}
    values[0] = current;
    values[1] = resident_peak_device_bytes.load(std::memory_order_relaxed);
}
