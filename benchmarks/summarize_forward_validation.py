"""Summarize the forward experiments, long runs and concentration audit."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"runs/performance/forward-search-20261127"


def read(path):
    return json.loads((DATA/path).read_text())


def compare(case):
    a, b = (case["summary"][mode] for mode in ("baseline", "balanced"))
    return dict(case=case["case"], model=case["model"], points=case["points"], size=case["size"],
                full_ms=[r["full"]["mean_ms"] for r in (a, b)],
                full_speedup=a["full"]["mean_ms"]/b["full"]["mean_ms"],
                gpu_median_ms=[r["gpu"]["median_ms"] for r in (a, b)],
                gpu_speedup=a["gpu"]["median_ms"]/b["gpu"]["median_ms"],
                quality_delta={k: b["quality"][k]-a["quality"][k] for k in ("psnr", "ms_ssim")},
                max_abs=b["difference"]["max_abs"], max_batch_error=b["max_batch_error"],
                batch_dispatches_per_frame={mode: next(r for r in case["rows"] if r["mode"] == mode)["batches"][0]["dispatches"]/16
                                            for mode in ("baseline", "balanced")})


def main():
    final = read(Path("final-render/results.json")); assert final["complete"]
    real = read(Path("real-occupancy.json")); assert real["complete"]
    synthetic = read(Path("synthetic.json")); assert synthetic["complete"]
    extended = read(Path("long-occupancy.json")); assert extended["complete"]
    soaks = []
    for case in ("kodak-c", "kodak-r", "div-c", "div-r", "large-c", "dense-r"):
        data = read(Path(f"soak-{case}.json")); assert data["complete"], case
        formal = [r for r in data["training_blocks"] if not r["diagnostic"]]
        steady = formal[1:]
        checkpoints = data["checkpoints"]
        windows = []
        for a, b in zip(checkpoints, checkpoints[1:]):
            blocks = [r for r in steady if a["step"] < r["last"] <= b["step"]]
            windows.append(dict(last=b["step"],
                steady_train_ms=sum(r["seconds"] for r in blocks)/sum(r["steps"] for r in blocks)*1000 if blocks else None,
                forward_ms=[b[m]["mean_ms"] for m in ("baseline", "balanced")],
                bbox_intersections=b["occupancy"]["bbox_intersections"],
                radius_median=b["occupancy"]["radius_median"], radius_max=b["occupancy"]["radius_max"]))
        soaks.append(dict(case=case, steps=data["steps"], model=data["model"], size=data["size"], points=data["points"],
            train_ms_per_step=sum(r["seconds"] for r in formal)/sum(r["steps"] for r in formal)*1000,
            startup_batch_seconds=formal[0]["seconds"],
            steady_train_ms_per_step=sum(r["seconds"] for r in steady)/sum(r["steps"] for r in steady)*1000,
            windows=windows,
            loss_range=[min(r["loss_min"] for r in data["training_blocks"]), max(r["loss_max"] for r in data["training_blocks"])],
            forward_speedups=[c["baseline"]["mean_ms"]/c["balanced"]["mean_ms"] for c in checkpoints],
            balanced_dispatches=[c["balanced"]["dispatches"] for c in checkpoints],
            balanced_retries=[c["balanced"]["retries"] for c in checkpoints],
            max_batch_error=max(c[m]["batch_error"] for c in checkpoints for m in ("baseline", "balanced")),
            cpu_sort_replay=any(b["dense_sort_replay"] for c in checkpoints for m in ("baseline", "balanced") for b in c[m]["gpu_batches"]),
            peak_rss_bytes=max(c["process_lifetime_peak_rss_bytes"] for c in checkpoints),
            bbox_max_by_checkpoint=[c["occupancy"]["bbox_max"] for c in checkpoints],
            center_max_by_checkpoint=[c["occupancy"]["center_max"] for c in checkpoints],
            final_quality={m: checkpoints[-1][m]["quality"] for m in ("baseline", "balanced")},
            final_legacy_quality=checkpoints[-1]["legacy_quality"],
            sampled_training_batches=[dict(last=r["last"], steps=e["steps_requested"],
                completed=e["steps_completed"], dispatches=e["dispatches"],
                synchronizations=e["synchronizations"], capacity_retries=e["capacity_retries"])
                for r in data["training_blocks"] for e in r["events"] if e["name"] == "training_batch"],
            final_lr=checkpoints[-1]["lr"], raw=f"runs/performance/forward-search-20261127/soak-{case}.json"))
    rr = real["rows"]
    potential = [r for r in rr if r["bbox_over_256"]]
    # Every tile capable of exceeding 256 effective contributions was sampled.
    # Unchecked tiles have <=256 bounding-box intersections, hence <=256 active.
    assert all(sum(t["bbox_count"] > 256 for t in r["densest_tile_pixel_samples"]) == r["bbox_over_256"] for r in potential)
    assert all(t["max_active_per_pixel"] <= 256 for r in potential for t in r["densest_tile_pixel_samples"])
    report = dict(date="2026-11-27", device="Apple M4 / macOS / FP32", status="complete",
        scope="Forward rendering experiments, long ordinary Cholesky/RS training, actual 24MP images and concentration",
        adopted=dict(name="32-bit bounded inference lists", preset="balanced", forward_flag=65536,
            eligibility="Full-contribution RGB inference, N>65535, <=8192 tiles; fixed ID list <=8 MiB",
            effect="Four GPU dispatches instead of six; 32-bit IDs; same ellipse filtering, alpha threshold and arithmetic",
            overflow="If any accepted tile list exceeds 256, discard partial output and continue with the general GPU pipeline; cache this routing for unchanged geometry",
            controls="--metal-forward baseline or use_metal_options(forward_mode='baseline') disables only this new routing",
            training="Training and backward shaders unchanged by the final forward optimization",
            protocol=4),
        tried_eight_approaches=[
            dict(name="small-tile direct loop", decision="reject: no stable full-forward gain"),
            dict(name="quad-level convex lower-bound cull", decision="reject: extra arithmetic slows rendering"),
            dict(name="fast exp2", decision="reject: no stable full-forward gain"),
            dict(name="32-Gaussian shared batch", decision="reject: mixed gains and regressions, including combinations"),
            dict(name="two pixels per thread", decision="reject: slower; additional threshold-order rounding differences"),
            dict(name="one pixel per thread", decision="reject: slower; additional threshold-order rounding differences"),
            dict(name="early compact tile histogram", decision="reject: count-pass filtering offsets the saved dispatch"),
            dict(name="32-bit bounded tile lists", decision="adopt only within 8 MiB; broad 24MP version and combination regressed")],
        prototype_measurements={folder: [dict(case=c["case"],
                ratios={mode: dict(full_speedup=c["summary"]["baseline"]["full"]["mean_ms"]/r["full"]["mean_ms"],
                                   gpu_speedup=c["summary"]["baseline"]["gpu"]["median_ms"]/r["gpu"]["median_ms"],
                                   difference=r["difference"],
                                   quality_delta={k: r["quality"][k]-c["summary"]["baseline"]["quality"][k] for k in ("psnr", "ms_ssim")})
                        for mode, r in c["summary"].items() if mode != "baseline"})
            for c in read(Path(folder)/"results.json")["rows"]]
            for folder in ("screen", "pixel-screen", "tight-screen", "wide-screen")},
        final_frozen_weight_comparisons=[compare(c) for c in final["rows"]],
        long_runs=soaks, total_training_steps=sum(r["steps"] for r in soaks),
        numerical_validation="Every checkpoint checks finite parameters, optimizer moments and gradients; each batch waits; unexpected CPU sorting raises; both modes render the same checkpoint weights",
        real_concentration=dict(checkpoints=len(rr), counts=sorted(set(r["points"] for r in rr)),
            total_tiles=sum(r["tiles"] for r in rr), bbox_dense_checkpoints=len(potential),
            bbox_dense_tiles=sum(r["bbox_over_256"] for r in rr),
            max_bbox_intersections=max(r["bbox_max"] for r in rr),
            max_gaussian_centers_per_tile=max(r["center_max"] for r in rr),
            pixels_with_more_than_256_active_contributions_found=False,
            proof="All potentially overfull bbox tiles have all their pixels evaluated; every other tile has <=256 bbox intersections",
            caveat="405 existing Kodak/DIV2K and 24MP checkpoints are an observed sample, not a distribution-free guarantee",
            raw="runs/performance/forward-search-20261127/real-occupancy.json"),
        long_final_concentration=extended,
        long_dense_image_difference=read(Path("long-dense-difference.json")),
        controlled_concentration=dict(cases=len(synthetic["rows"]), method=synthetic["method"],
            examples=[r for r in synthetic["rows"] if r["model"] == "cholesky" and r["gaussian_scale"] == 4 and
                      (r["spread_pixels"] == 0 or r["points"] == 4096)],
            conclusion="First-256 truncation can cause large local intensity errors when concentrated; full sum is not merely reordered legacy output",
            raw="runs/performance/forward-search-20261127/synthetic.json"),
        measurement_boundaries=dict(
            frozen="Seven trained checkpoints, six interleaved rounds, 100 warmup +200 synchronous CPU-output frames per mode/round; separate five batches x16 complete GPU frames; fixed weights",
            controls="30K/50K and >8192-tile cases deliberately take identical kernels in both modes and measure system variation; no universal speedup claim",
            long="Four 20017-step fits, one 6001-step 24MP Cholesky fit and 5001-step continuation of a 20K RS checkpoint; checkpoints outside timed training. Raw blocks retained; inclusive training timing and steady timing excluding the first 16-step startup/compilation batch are separate",
            quality="FP32 PSNR/full-resolution MS-SSIM; synthetic metrics compare reconstructed images, not a photograph",
            rss="OS process-lifetime high-water RSS, includes monitoring, both inference modes, metrics and diagnostics"),
        regression=dict(tests=88, command="GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests -v",
                        log="runs/performance/forward-search-20261127/tests.log",
                        log_sha256=hashlib.sha256((DATA/"tests.log").read_bytes()).hexdigest()),
        limitations=["Forward timing varies on unchanged control paths; use repeated frozen-weight comparisons and deterministic dispatch counts",
                     "Ordinary training windows gradually slowed by 15-51% while bbox intersections and radii grew; training/backward kernels were not changed. Dense continuation windows remained within about 1%. This is distinct from the reversible short-window inference spikes",
                     "24MP-wide fixed lists were rejected; 24MP continues on the existing general GPU route",
                     "GPU general-bin continuation is intentional for genuine list overflow; it is not CPU sorting",
                     "The forward optimization does not change the previously adopted balanced full-sum versus legacy first-256 distinction"],
        source_snapshots={k: f"runs/performance/forward-search-20261127/{k}" for k in
                          ("baseline-source", "experiment-source-v1", "experiment-source-v2", "experiment-source-v3", "final-source")},
        artifacts="runs/performance/forward-search-20261127",
        reproduce=[".venv/bin/python benchmarks/forward_search.py --output runs/performance/forward-recheck --rounds 6 --frames 200 --warmup 100 --batches 5",
                   ".venv/bin/python benchmarks/forward_soak.py --case div-c --steps 20017 --output runs/performance/forward-soak-recheck.json",
                   ".venv/bin/python benchmarks/concentration_audit.py real --output runs/performance/real-concentration-recheck.json",
                   ".venv/bin/python benchmarks/concentration_audit.py synthetic --output runs/performance/synthetic-concentration-recheck.json",
                   ".venv/bin/python benchmarks/forward_search.py --source-root runs/performance/forward-search-20261127/experiment-source-v3 --modes baseline small quad exp2 batch32 pair pixel tight wide --output runs/performance/forward-prototype-recheck"])
    report["raw_json_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(DATA.rglob("*.json")) if "source" not in str(p.relative_to(DATA))}
    def source_hash(root):
        digest = hashlib.sha256()
        for path in sorted([*root.glob("*.py"), *(root/"gsplat").rglob("*")]):
            if path.is_file() and path.suffix in (".py", ".inc", ".h", ".mm", ".cpp"):
                digest.update(str(path.relative_to(root)).encode()); digest.update(path.read_bytes())
        return digest.hexdigest()
    report["final_source_sha256"] = source_hash(ROOT)
    assert report["final_source_sha256"] == source_hash(DATA/"final-source")
    out = ROOT/"reports/forward-validation-20261127.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    print(out)


if __name__ == "__main__": main()
