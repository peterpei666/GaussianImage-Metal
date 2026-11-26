// Included after metal_resident_host.h; the renderer and trainer share kernels.
namespace {
struct TrainingOptions {
    unsigned count, kind, step, bf16;
    float lr, beta1, beta2, beta3, eps, weight_decay;
    float step_size, step_size_diff, correction3_sqrt;
    unsigned no_prox;
    float complement1, complement2, complement3, decay_factor;
    unsigned clamp_mask;
};
static_assert(sizeof(TrainingOptions) == 76, "Training options ABI");

struct TrainingSession : ResidentSession {
    void initialize(const Buffer* inputs) {
        unsigned i = 0;
        for (auto slot : {TrainParameters, TrainFirst, TrainSecond, TrainDifference,
                          TrainPrevious, Opacity, Background, TrainBounds, TrainTarget}) {
            upload(slot, inputs[i++]);
        }
        buffer(Means, n*8); buffer(Shape, n*(kind ? 8 : 12));
        buffer(Rotation, n*4); buffer(Colors, n*12);
        buffer(TrainGradient, n*32);
        std::memset(pool.buffers[TrainGradient].contents, 0, n*32);
        buffer(TrainLossParts, loss_part_count()*4); buffer(TrainLoss, 4);
    }

    void options(id<MTLComputeCommandEncoder> encoder, const TrainingOptions& option) {
        scalar(encoder, &option, sizeof(option), 0);
    }

    void transform(ResidentCommands& commands, const TrainingOptions& option) {
        auto encoder = commands.stage(8);
        select(encoder, @"training_transform"); options(encoder, option);
        unsigned index = 1;
        for (auto slot : {TrainParameters, TrainBounds, Means, Shape, Rotation, Colors}) {
            bind(encoder, slot, index++);
        }
        linear(encoder, n);
    }

    void loss_and_update(ResidentCommands& commands, const TrainingOptions& option) {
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
        encode_backward(commands, false, option.bf16 != 0);
        encoder = commands.stage(11);
        select(encoder, @"training_parameter_backward"); options(encoder, option);
        unsigned index = 1;
        for (auto slot : {TrainParameters, Means, TrainBounds, GradMean, GradShape,
                          GradRotation, GradColor, TrainGradient}) bind(encoder, slot, index++);
        linear(encoder, n);
        encoder = commands.stage(12);
        select(encoder, @"training_adan"); options(encoder, option);
        index = 1;
        for (auto slot : {TrainParameters, TrainGradient, TrainFirst, TrainSecond,
                          TrainDifference, TrainPrevious, Metadata, SortFlag}) bind(encoder, slot, index++);
        linear(encoder, n*8);
    }

    void complete(ResidentCommands& commands) {
        resources();
        auto start = Clock::now();
        commands.finish();
        profile.summary.submit_wait_seconds += seconds_since(start);
    }

    void step(const TrainingOptions& option, bool detailed, float* loss, int* status) {
        profile = ResidentProfile{};
        for (;;) {
            allocate(); allocate_backward(capacity, option.bf16 != 0);
            ResidentCommands commands(context(), profile, detailed);
            clear_forward(commands); clear_backward(commands);
            auto start = Clock::now();
            transform(commands, option);
            encode_projection(commands); encode_scan(commands); encode_sort(commands); encode_render(commands, option.bf16 ? 3 : 1, fused_loss() ? &option.clamp_mask : nullptr);
            loss_and_update(commands, option);
            profile.summary.encoding_seconds += seconds_since(start);
            complete(commands);
            unsigned metadata[11];
            download(Metadata, {metadata, sizeof(metadata), 1});
            intersections = metadata[0];
            if (metadata[1] == 3) throw std::runtime_error("Intersection count exceeds int32 range");
            if (metadata[1] == 2) {
                capacity = intersections;
                ++profile.retries;
                continue;
            }
            download(SortFlag, {status, 4, 1});
            if (!*status) download(TrainLoss, {loss, 4, 1});
            return;
        }
    }

    void sorted(const Buffer& ids, const TrainingOptions& option, bool detailed, float* loss) {
        if (ids.bytes != intersections*4) throw std::invalid_argument("Sorted ID count mismatch");
        upload(SortedIds, ids);
        ResidentCommands commands(context(), profile, detailed);
        commands.clear(pool.buffers[SortFlag]); clear_backward(commands);
        auto start = Clock::now();
        encode_render(commands, option.bf16 ? 3 : 1, fused_loss() ? &option.clamp_mask : nullptr); loss_and_update(commands, option);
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
