"""Per-operator FP32 and logical buffer traffic model for the 2D Metal paths.

Byte counts describe shader-facing buffer payload. They do not predict physical
DRAM traffic. Scalar FP32 counts exclude special math, integer ops and shuffles.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def count_raster(xy, radii, conic, opacity, ids, bins, width, height, gradient=None):
    import numpy as np

    a, b, c = conic.T
    off = abs(b)
    lower, upper = np.minimum(a-off, c-off), np.maximum(a, c)+off
    bounded = (opacity >= 0) & (opacity <= 1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        base = np.where(bounded & np.isfinite(upper) & (lower > upper*.001),
                        np.ceil(np.sqrt(16/lower))+1, np.inf)
        product = a*c
        det = product-b*b
        ellipse = bounded & (a > 0) & (c > 0) & (product > 1.e-30) & (product < 1.e30) & (det > .001*product)
        ex = np.where(ellipse, np.minimum(base, np.sqrt(12.5*(c/det))+.25), base)
        ey = np.where(ellipse, np.minimum(base, np.sqrt(12.5*(a/det))+.25), base)

    raw = bins[:, 1]-bins[:, 0]
    selected = np.minimum(raw, 256)
    dense = bool(np.any(raw > 256))
    tiles = np.repeat(np.arange(len(bins)), selected)
    starts = np.repeat(np.cumsum(selected)-selected, selected)
    gaussian = ids[bins[tiles, 0] + np.arange(len(tiles))-starts]
    tiles_x = (width+15)//16
    tx, ty = (tiles % tiles_x)*16, (tiles // tiles_x)*16
    offsets = np.arange(16, dtype=np.float32)
    work = dict(points=len(xy), projected=int(np.count_nonzero(radii > 0)), pixels=width*height,
                width=width, height=height, tiles=len(bins), dense=dense, raw_hits=int(raw.sum()),
                dense_tiles=int(np.count_nonzero(raw > 256)), render_hits=0)
    counts = {"train": selected.copy(), "render": np.zeros_like(selected)}
    fields = ("fwd_sigma", "fwd_exp", "fwd_rgb", "bwd_sigma", "bwd_exp", "bwd_load_rgb", "bwd_nonzero_rgb")
    work.update(dict.fromkeys(fields, 0))
    for first in range(0, len(tiles), 1024):
        sl = slice(first, first+1024)
        g = gaussian[sl]
        px, py = tx[sl], ty[sl]
        dx = xy[g, 0, None] - (px[:, None]+offsets).astype(np.float32)
        dy = xy[g, 1, None] - (py[:, None]+offsets).astype(np.float32)
        local_x = xy[g, 0, None]-px[:, None].astype(np.float32)
        local_y = xy[g, 1, None]-py[:, None].astype(np.float32)
        mask_x = ~(abs(local_x-offsets) > ex[g, None])
        mask_y = ~(abs(local_y-offsets) > ey[g, None])
        keep = np.ones(len(g), dtype=bool) if dense else (mask_x.any(axis=1) & mask_y.any(axis=1))
        np.add.at(counts["render"], tiles[sl][keep], 1)
        qx = mask_x.reshape(-1, 8, 2).any(axis=2).repeat(2, axis=1)
        qy = mask_y.reshape(-1, 8, 2).any(axis=2).repeat(2, axis=1)
        fwd = qx[:, None, :] & qy[:, :, None]
        in_image = ((px[:, None]+offsets < width)[:, None, :] &
                    (py[:, None]+offsets < height)[:, :, None])
        bwd = in_image & ~(abs(dx) > ex[g, None])[:, None, :] & ~(abs(dy) > ey[g, None])[:, :, None]
        dx, dy = dx[:, None, :], dy[:, :, None]
        sigma = .5*((a[g,None,None]*dx)*dx+(c[g,None,None]*dy)*dy)+(b[g,None,None]*dx)*dy
        eligible = ~((sigma < 0) | (bounded[g,None,None] & (sigma > 6)))
        with np.errstate(over="ignore", invalid="ignore"):
            accepted = ~(np.minimum(1, opacity[g,None,None]*np.exp(np.where(eligible, -sigma, -np.inf))) < 1/255)
        fwd_exp, bwd_exp = fwd & eligible, bwd & eligible
        grad_reads = bwd_exp & accepted
        nonzero = grad_reads
        if gradient is not None:
            # Clipped indices for edge lanes. The in-image mask suppresses those lanes.
            ix = np.minimum(px[:,None]+np.arange(16), width-1)
            iy = np.minimum(py[:,None]+np.arange(16), height-1)
            nonzero = grad_reads & gradient[iy[:,:,None], ix[:,None,:]]
        for name, mask in zip(fields, (fwd, fwd_exp, fwd_exp & accepted, bwd, bwd_exp, grad_reads, nonzero)):
            work[name] += int(np.count_nonzero(mask))

    for mode, lengths in counts.items():
        widths = np.maximum(32, np.exp2(np.ceil(np.log2(np.maximum(lengths, 1)))).astype(int))
        levels = np.log2(widths).astype(int)
        work[f"{mode}_sort_pairs"] = int(np.sum(np.where(lengths >= 2, widths*levels*(levels+1)//4, 0)))
        work[f"{mode}_nonempty"] = int(np.count_nonzero(lengths))
        work[f"{mode}_hits"] = int(lengths.sum())
    work["gradient_zero_mask_measured"] = gradient is not None
    return work


def capture_training_work(trainer):
    import torch
    from gsplat.resident import _buffers, _check

    state = trainer._state
    n, w, h = trainer.count, trainer.model.W, trainer.model.H
    _, intersections = state.profile()
    xy = torch.empty((n, 2))
    radii = torch.empty(n, dtype=torch.int32)
    conic = torch.empty((n, 3))
    grad = torch.empty((h, w, 3))
    ids = torch.empty(intersections, dtype=torch.int32)
    bins = torch.empty((((w+15)//16)*((h+15)//16), 2), dtype=torch.int32)
    _check(state.library.gi_training_geometry(state.handle,
           _buffers((None, None, None, xy, radii, conic, grad, None, ids, bins, None))))
    return count_raster(xy.numpy(), radii.numpy(), conic.numpy(),
                        trainer.model._opacity.detach().numpy().reshape(-1),
                        ids.numpy(), bins.numpy(), w, h, (grad != 0).any(dim=-1).numpy())


def budgets(work, model, phase, fp32, bandwidth, *, fixed_id_bytes=0, fused_vjp=False, backward_work_order_bytes=0):
    n, p, t, raw = (work[k] for k in ("points", "pixels", "tiles", "raw_hits"))
    kept, hits = work["render_hits"], work["train_hits"]
    fwd = 11*work["fwd_sigma"] + work["fwd_exp"] + 6*work["fwd_rgb"]
    bwd = 7*work["bwd_sigma"] + work["bwd_exp"] + 25*work["bwd_nonzero_rgb"]
    projection_ops = (65 if model == "rs" else 50)*n
    # Bytes denote logical reads/writes of modeled buffers. Min/max, exp,
    # divide, sqrt, trig, atomics and SIMDs are outside the FP32 add/mul budget.
    projection_bytes = 96 if phase == "render" and fixed_id_bytes else 116
    project = (projection_bytes*n+4*t, projection_ops, "sqrt/division; RS adds sin/cos")
    prefix = (16*t+48, 0, "integer prefix and barriers")
    raw_count = (12*n+8*raw, 0, "integer bbox and histogram atomics")
    scatter = (12*n+12*raw, 0, "atomic cursors and sparse IDs")
    regular_sort = (8*t+8*hits, 0, f"{work['train_sort_pairs']} integer compare-exchanges")
    id_bytes = fixed_id_bytes or 4
    if phase == "render":
        # Fixed lists are the stable, precise production path for these 30K scenes.
        rows = {
            "project": project,
            "bin2d_scatter": (20*n+8*raw+id_bytes*kept, 2*raw, f"{raw} packed histogram/append atomics"),
            "bin2d_simd_sort": (12*t+2*id_bytes*kept+8*work["render_nonempty"], 0,
                                f"{work['render_sort_pairs']} integer compare-exchanges; tile totals"),
            "raster_forward": (12*p+(48+id_bytes)*kept+8*t, fwd, f"{work['fwd_exp']} exp; SIMD coverage and clamp"),
        }
        if work["dense"]:
            rows["bin2d_count"] = raw_count
            rows["bin2d_prefix"] = prefix
            rows["bin2d_scatter"] = scatter
            rows["bin2d_simd_sort"] = regular_sort
    else:
        rows = {
            "parameter_transform": (64*n, (7 if model == "rs" else 3)*n, "tanh; RS adds sigmoid"),
            "project": project,
            "bin2d_count": raw_count,
            "bin2d_prefix": prefix,
            "bin2d_scatter": scatter,
            "bin2d_simd_sort": regular_sort,
            "raster_forward_mse_gradient": (24*p+(48+id_bytes)*hits+16*t, fwd+12*p, f"{work['fwd_exp']} exp; MSE SIMD reduction"),
            "mse_reduce": (8*t+4, 2*t, "one threadgroup and reduction"),
            "raster_backward_direct": (84*n+12*work["bwd_load_rgb"]+backward_work_order_bytes, bwd,
                                       f"{work['bwd_exp']} exp; gradient reads; SIMD reductions"),
            "project_backward": (88*n, (100 if model == "rs" else 70)*n, "projection VJP; source-level estimate"),
            "parameter_backward": (84*n, (15 if model == "rs" else 9)*n, "RS sigmoid and derivative"),
            "adan_update": (352*n, 19*8*n, "per parameter sqrt and divisions; optimizer state"),
            "training_batch_record": (24, 0, "one thread; status and loss"),
        }
        if fixed_id_bytes:
            del rows["bin2d_count"], rows["bin2d_prefix"]
            rows["bin2d_scatter"] = (12*n+(8+id_bytes)*raw, 2*raw, f"{raw} fixed-list append atomics")
            rows["bin2d_simd_sort"] = (12*t+2*id_bytes*hits+8*work["train_nonempty"], 0,
                                       f"{work['train_sort_pairs']} integer compare-exchanges; tile totals")
        if fused_vjp:
            projection_backward, parameter_backward = rows["project_backward"], rows.pop("parameter_backward")
            rows["project_backward"] = ((120 if model == "rs" else 100)*n,
                                         projection_backward[1]+parameter_backward[1],
                                         "fused projection and parameter VJPs")
    return {
        name: dict(logical_bytes=b, fp32_addmul=ops, bandwidth_us=b/bandwidth/1e3,
                   fp32_us=ops/fp32/1e6, ideal_us=max(b/bandwidth/1e3, ops/fp32/1e6),
                   other=other)
        for name, (b, ops, other) in rows.items()
    }


def stages(events, operation, *, clean=True):
    """Keep each stage aligned with the exact profiled submission."""
    records = []
    for event in events:
        if not event.get("stage_only"):
            count = event.get("steps_requested", 1)
            valid = event.get("steps_completed", count) == count and not event.get("capacity_retries")
            if event["name"] == "resident_forward":
                valid = valid and event.get("synchronizations") == 1
            if event["name"] != operation:
                records.append(None)
            else:
                records.append((event, {}, count, valid))
        elif not event.get("aggregate") and records and records[-1] is not None:
            _, durations, count, _ = records[-1]
            durations[event["name"].removeprefix("resident_stage.")] = event["gpu_seconds"]*1e6/count
    return [row for row in records if row is not None and (row[3] or not clean)]


def summarize_run(root, fp32, bandwidth):
    import math
    stats = []
    for path in sorted(root.glob("*/*/*/diagnostic.json")):
        diagnostic = json.loads(path.read_text())["phases"]
        work = diagnostic["training_diagnostic"]["work"]
        if work is None:
            continue
        dataset, model, scene = path.relative_to(root).parts[:3]
        for phase in ("render", "training"):
            if phase == "render":
                modes = {"production": diagnostic["render"]["production_diagnostic"],
                         "counters": diagnostic["render"]["pass_diagnostic"]}
                operation = "resident_forward"
            else:
                modes = {item["mode"]: item["events"] for item in diagnostic["training_diagnostic"]["events"]}
                operation = ("training_batch" if any(e["name"] == "training_batch" for e in modes["production"])
                             else "training_step")
            phase_work = diagnostic["render"].get("work", work) if phase == "render" else work
            sampled = stages(modes["counters"], operation)
            fixed_id_bytes = max((r[0].get("fixed_tile_id_bytes", 0) for r in sampled), default=0)
            backward_work_order_bytes = max((r[0].get("backward_work_order_bytes", 0) for r in sampled), default=0)
            fused_vjp = phase == "training" and bool(sampled) and all(
                "project_backward" in r[1] and "parameter_backward" not in r[1] for r in sampled)
            estimates = budgets(phase_work, model, phase, fp32, bandwidth,
                                fixed_id_bytes=fixed_id_bytes, fused_vjp=fused_vjp,
                                backward_work_order_bytes=backward_work_order_bytes)
            observed = {name: [row[1][name] for row in sampled if name in row[1]]
                        for name in estimates}
            production = stages(modes["production"], operation)
            all_production = stages(modes["production"], operation, clean=False)
            expected_dispatches = 4 if phase == "render" and not phase_work["dense"] else None
            for name, estimate in estimates.items():
                values = observed[name]
                if not values:
                    continue
                value = median(values)
                stats.append(dict(dataset=dataset, model=model, scene=scene, phase=phase,
                                  stage=name, measured_us=value, **estimate,
                                  multiple=value/estimate["ideal_us"], good_samples=len(sampled),
                                  production_samples=len(all_production),
                                  clean_production_samples=len(production),
                                  fallback_samples=len(all_production)-len(production),
                                  dispatches=median(r[0]["dispatches"] for r in production) if production else None,
                                  expected_render_dispatches=expected_dispatches))
            for key in ("gpu_seconds", "commit_to_gpu_seconds", "gpu_to_return_seconds", "native_seconds",
                        "encoding_seconds", "copy_in_seconds", "copy_out_seconds"):
                values = [r[0][key]*1e6/r[2] for r in production if key in r[0] and math.isfinite(r[0][key])]
                if values:
                    stats.append(dict(dataset=dataset, model=model, scene=scene, phase=phase,
                                      stage=f"production.{key}", measured_us=median(values),
                                      production_samples=len(all_production), clean_production_samples=len(production),
                                      fallback_samples=len(all_production)-len(production)))
    write_tables(root, stats, fp32, bandwidth)


def write_tables(root, rows, fp32, bandwidth):
    from collections import defaultdict

    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["model"], row["phase"], row["stage"])].append(row)
    table = []
    for key, samples in groups.items():
        group = dict(zip(("dataset", "model", "phase", "stage"), key))
        table.append(dict(**group, scenes=len(samples), **{
            field: median(r[field] for r in samples if r.get(field) is not None)
            for field in ("measured_us", "bandwidth_us", "fp32_us", "ideal_us", "multiple", "dispatches")
            if any(r.get(field) is not None for r in samples)
        }))
    document = dict(peak_fp32_tflops_assumed=fp32, peak_dram_gbs=bandwidth, groups=table, rows=rows)
    (root/"operator_roofline.json").write_text(json.dumps(document, indent=2)+"\n")
    columns = ("dataset", "model", "phase", "stage", "scenes", "measured_us", "bandwidth_us",
               "fp32_us", "ideal_us", "multiple", "dispatches")
    with (root/"operator_roofline_groups.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--fp32-tflops", type=float, default=4.0)
    parser.add_argument("--dram-gbs", type=float, default=120.0)
    args = parser.parse_args()
    if min(args.fp32_tflops, args.dram_gbs) <= 0:
        parser.error("Peak rates must be positive")
    summarize_run(args.run, args.fp32_tflops, args.dram_gbs)
