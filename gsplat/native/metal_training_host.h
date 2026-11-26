// Included after metal_resident_host.h; the renderer and trainer share kernels.
namespace {
struct TrainingOptions {
    unsigned count, kind, step, bf16;
    float lr, beta1, beta2, beta3, eps, weight_decay;
    float step_size, step_size_diff, correction3_sqrt;
    unsigned no_prox;
    float complement1, complement2, complement3, decay_factor;
    unsigned clamp_mask, bound_stride;
};
static_assert(sizeof(TrainingOptions) == 80, "Training options ABI");

struct TrainingSession : ResidentSession {
    void initialize(const Buffer* inputs) {
        unsigned i = 0;
        for (auto slot : {TrainParameters, TrainFirst, TrainSecond, TrainDifference,
                          TrainPrevious, Opacity, Background, TrainBounds, TrainTarget}) {
            upload(slot, inputs[i++]);
        }
        if (inputs[i].bytes) upload(TrainingWorkOrder, inputs[i]);
        buffer(Means, n*8); buffer(Shape, n*(kind ? 8 : 12));
        buffer(Rotation, n*4); buffer(Colors, n*12);
        buffer(TrainGradient, n*32);
        std::memset(pool.buffers[TrainGradient].contents, 0, n*32);
        buffer(TrainLossParts, loss_part_count()*4); buffer(TrainLoss, 4);
    }

    void options(id<MTLComputeCommandEncoder> encoder, const TrainingOptions& option) {
        scalar(encoder, &option, sizeof(option), 0);
    }

    void transform(ResidentCommands& commands, const TrainingOptions& option, unsigned batched = 0) {
        auto encoder = commands.stage(8);
        select(encoder, @"training_transform"); options(encoder, option);
        unsigned index = 1;
        for (auto slot : {TrainParameters, TrainBounds, Means, Shape, Rotation, Colors}) {
            bind(encoder, slot, index++);
        }
        bind(encoder, batched ? TrainBatchState : Metadata, 7);
        scalar(encoder, &batched, 4, 8);
        linear(encoder, n);
    }

    void loss_and_update(ResidentCommands& commands, const TrainingOptions& option,
                         bool dense_fallback = false, unsigned batched = 0) {
        const unsigned pixels = raster.width*raster.height;
        if (!fused_loss()) {
            auto encoder = commands.stage(9);
            select(encoder, @"training_mse_gradient"); scalar(encoder, &pixels, 4, 0);
            bind(encoder, Image, 1); bind(encoder, TrainTarget, 2); bind(encoder, TrainLossParts, 3);
            scalar(encoder, &option.clamp_mask, 4, 4);
            [encoder dispatchThreadgroups:MTLSizeMake((pixels+255)/256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ++profile.dispatches;
        }
        auto encoder = commands.stage(10);
        select(encoder, @"training_mse_reduce"); scalar(encoder, &pixels, 4, 0);
        bind(encoder, TrainLossParts, 1); bind(encoder, TrainLoss, 2);
        const unsigned parts = loss_part_count();
        scalar(encoder, &parts, 4, 3); linear(encoder, 256, 256);
        encode_raster_backward(commands, option.bf16 != 0, dense_fallback ? 1 : 3);
        encoder = commands.stage(6);
        select(encoder, @"training_projection_backward"); options(encoder, option);
        unsigned index = 1;
        for (auto slot : {TrainParameters, Means, TrainBounds, Shape, Rotation, Conic,
                          GradConic, GradXY, Radii, GradColor, TrainGradient}) bind(encoder, slot, index++);
        bind(encoder, batched ? TrainBatchState : Metadata, 12);
        scalar(encoder, &batched, 4, 13);
        const unsigned dims[] = {raster.width, raster.height, 1};
        scalar(encoder, dims, sizeof(dims), 14);
        linear(encoder, n);
        encoder = commands.stage(12);
        select(encoder, @"training_adan"); options(encoder, option);
        index = 1;
        for (auto slot : {TrainParameters, TrainGradient, TrainFirst, TrainSecond,
                          TrainDifference, TrainPrevious, Metadata, SortFlag}) bind(encoder, slot, index++);
        bind(encoder, batched ? TrainBatchState : Metadata, 9);
        scalar(encoder, &batched, 4, 10);
        linear(encoder, n*8);
    }

    void complete(ResidentCommands& commands) {
        resources();
        auto start = Clock::now();
        commands.finish();
        profile.summary.submit_wait_seconds += seconds_since(start);
    }

    void allocate_training(bool bf16) {
        allocate(); allocate_backward(capacity, bf16);
        // Expose the usable space in the page-rounded backing buffers.
        std::size_t available = pool.buffers[SortedIds].length / 4;
        if (bf16) {
            available = std::min(available, std::size_t(pool.buffers[Partials].length / 28));
            available = std::min(available, std::size_t(pool.buffers[Next].length / 4));
        }
        capacity = unsigned(std::min(available, std::size_t(0x7fffffff)));
    }

    void step(const TrainingOptions& option, bool detailed, float* loss, int* status) {
        fixed_training_bins = false;
        profile = ResidentProfile{};
        direct_bins = true;
        for (;;) {
            allocate_training(option.bf16 != 0);
            ResidentCommands commands(context(), profile, detailed);
            clear_backward(commands);
            auto start = Clock::now();
            transform(commands, option);
            encode_projection(commands, true); encode_sort(commands, 1); encode_render(commands, option.bf16 ? 3 : 1, fused_loss() ? &option.clamp_mask : nullptr);
            loss_and_update(commands, option);
            profile.summary.encoding_seconds += seconds_since(start);
            complete(commands);
            unsigned metadata[11];
            download(Metadata, {metadata, sizeof(metadata), 1});
            intersections = metadata[0];
            if (metadata[1] == 3) throw std::runtime_error("Intersection count exceeds int32 range");
            if (metadata[1] == 2) {
                const auto headroom = std::size_t(capacity) + capacity/8;
                capacity = unsigned(std::min(std::max(headroom, std::size_t(intersections)),
                                             std::size_t(0x7fffffff)));
                ++profile.retries;
                continue;
            }
            download(SortFlag, {status, 4, 1});
            if ((metal_options & 1024) && supports_fixed_tiles()) {
                const auto* counts = static_cast<const unsigned*>(pool.buffers[TileCounts].contents);
                for (unsigned tile = 0; tile < tiles(); ++tile)
                    if (counts[tile] > 256) { prefer_general = true; break; }
            }
            if (!*status) download(TrainLoss, {loss, 4, 1});
            return;
        }
    }

    void batch(const TrainingOptions* options, unsigned count, bool detailed, float* losses, unsigned* completed) {
        profile = ResidentProfile{};
        direct_bins = true;
        allocate_training(false);
        const bool fixed = supports_fixed_tiles();
        if (fixed) allocate_fixed_ids();
        buffer(TrainBatchState, 4);
        buffer(TrainBatchLosses, std::size_t(count)*4);
        *static_cast<unsigned*>(pool.buffers[TrainBatchState].contents) = 0;
        ResidentCommands commands(context(), profile, detailed);
        const auto encode_start = Clock::now();
        for (unsigned i = 0; i < count; ++i) {
            const auto& option = options[i];
            // After an error, preserve the last transformed parameters for the
            // remaining scratch-only dispatches instead of reading an invalid update.
            transform(commands, option, 1);
            if (fixed) {
                encode_projection(commands, true, tiles(), 1);
                encode_fixed_sort(commands, 0);
            } else {
                encode_projection(commands, true); encode_sort(commands, 1);
            }
            encode_render(commands, 1, fused_loss() ? &option.clamp_mask : nullptr,
                          fixed ? FixedIds : SortedIds);
            loss_and_update(commands, option, false, 1);
            auto encoder = commands.stage(23);
            select(encoder, @"training_batch_record"); scalar(encoder, &i, 4, 0);
            bind(encoder, Metadata, 1); bind(encoder, SortFlag, 2); bind(encoder, TrainLoss, 3);
            bind(encoder, TrainBatchState, 4); bind(encoder, TrainBatchLosses, 5);
            linear(encoder, 1, 1);
        }
        profile.summary.encoding_seconds += seconds_since(encode_start);
        complete(commands);
        unsigned status;
        download(TrainBatchState, {&status, 4, 1});
        if (status & 0x80000000u) *completed = status & 0x7fffffffu;
        else *completed = status ? status-1 : count;
        if (fixed && (metal_options & 1024) && status && !(status & 0x80000000u)) prefer_general = true;
        // On a non-finite loss, the remaining encoded steps reuse the last
        // transformed parameters. Their scratch still has the fixed layout.
        const bool saved_geometry = *completed == count || (fixed && (status & 0x80000000u));
        fixed_training_bins = fixed && saved_geometry;
        if (saved_geometry) {
            intersections = *static_cast<const unsigned*>(pool.buffers[Metadata].contents);
        }
        download(TrainBatchLosses, {losses, std::size_t(*completed)*4, 1});
    }

    void sorted(const Buffer& ids, const TrainingOptions& option, bool detailed, float* loss) {
        if (ids.data) {
            if (ids.bytes != intersections*4) throw std::invalid_argument("Sorted ID count mismatch");
            upload(SortedIds, ids);
        }
        restore_sort_metadata();
        ResidentCommands commands(context(), profile, detailed);
        commands.clear(pool.buffers[SortFlag]); clear_backward(commands);
        auto start = Clock::now();
        encode_render(commands, option.bf16 ? 3 : 1, fused_loss() ? &option.clamp_mask : nullptr); loss_and_update(commands, option, true);
        profile.summary.encoding_seconds += seconds_since(start);
        complete(commands);
        download(TrainLoss, {loss, 4, 1});
    }
};
}

extern "C" const char* gi_training_create(
    const char* source, unsigned n, unsigned width, unsigned height, unsigned kind, unsigned options,
    const Buffer* inputs, void** result
) {
    return resident_api([&] {
        auto session = std::make_unique<TrainingSession>();
        session->source = source; session->n = n; session->kind = kind; session->metal_options = options;
        session->raster = {width, height, 16, 16, (width+15)/16, 3, 1, 0, 0};
        session->capacity = std::max(1024u, n*4);
        session->initialize(inputs);
        *result = session.release();
    });
}
extern "C" void gi_training_release(void* handle) { delete static_cast<TrainingSession*>(handle); }
extern "C" const char* gi_training_step(
    void* handle, const TrainingOptions* options, int detailed, float* loss, int* status
) {
    return resident_api([&] {
        auto& session = *static_cast<TrainingSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.step(*options, detailed != 0, loss, status);
    });
}
extern "C" const char* gi_training_batch(
    void* handle, const TrainingOptions* options, unsigned count, int detailed, float* losses, unsigned* completed
) {
    return resident_api([&] {
        auto& session = *static_cast<TrainingSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.batch(options, count, detailed != 0, losses, completed);
    });
}
extern "C" const char* gi_training_sorted(
    void* handle, const Buffer* ids, const TrainingOptions* options, int detailed, float* loss
) {
    return resident_api([&] {
        auto& session = *static_cast<TrainingSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.sorted(ids[0], *options, detailed != 0, loss);
    });
}
extern "C" const char* gi_training_snapshot(void* handle, const Buffer* outputs) {
    return resident_api([&] {
        auto& session = *static_cast<TrainingSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        unsigned index = 0;
        for (auto slot : {TrainParameters, TrainFirst, TrainSecond, TrainDifference, TrainPrevious, TrainGradient}) {
            if (outputs[index].bytes) session.download(slot, outputs[index]);
            ++index;
        }
    });
}

extern "C" const char* gi_training_geometry(void* handle, const Buffer* outputs) {
    return resident_api([&] {
        auto& session = *static_cast<TrainingSession*>(handle);
        std::lock_guard<std::mutex> guard(session.lock);
        session.compact_training_bins();
        // Reconstruct indices only for diagnostics. The packed geometry still
        // represents the forward pass before Adan updated the master weights.
        if (!session.backward_bf16 && (outputs[7].bytes || outputs[10].bytes)) {
            ResidentProfile diagnostic;
            ResidentCommands commands(session.context(), diagnostic, false);
            session.encode_render(commands, 2);
            commands.finish();
        }
        unsigned index = 0;
        for (auto slot : {Means, Shape, Rotation, XY, Radii, Conic, Image, FinalIdx, SortedIds, Bins, Partials}) {
            if (outputs[index].bytes) {
                if (slot == Partials) session.download_tile_partials(outputs[index]);
                else session.download(slot, outputs[index]);
            }
            ++index;
        }
    });
}
