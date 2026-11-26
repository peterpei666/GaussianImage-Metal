"""Archive retained historical sources and rejected variants using new refs only."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.archive_explorations import git

DATA = ROOT/"runs/performance/mainline-finalization-20261127"
BASE = "explore/full-sum-forward-20261127"
BLOBS = {}


def digest(data): return hashlib.sha256(data).hexdigest()


def create(branch, root, complete, override=None, file_names=None):
    candidates = (root/name for name in file_names) if file_names is not None else root.rglob("*")
    source = {str(p.relative_to(root)): p.read_bytes() for p in candidates
              if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"}
    metadata = dict(branch=branch, source=str(root.relative_to(ROOT)), complete_snapshot=complete,
                    files=len(source), source_sha256=digest(b"".join(k.encode()+source[k] for k in sorted(source))),
                    preset_override=override,
                    validation="Historical source preserved; old snapshots are not asserted compatible with later tests. Partial snapshots are evidence only.")
    if file_names is not None:
        metadata.update(type="loose analysis scripts and source evidence", file_selection=sorted(file_names))
    if complete:
        updates = dict(source)
        if override:
            backend = updates["gsplat/backend.py"].decode()
            updates["experiments/original_backend.py"] = backend.encode()
            for family, flags in override.items():
                if family == "raster":
                    backend, count = re.subn(r'^_RASTER_PRESETS = .*$',
                        f'_RASTER_PRESETS = {{"legacy": 0, "balanced": {flags}, "aggressive": {flags}}}', backend, flags=re.M)
                    assert count == 1
                    backend = re.sub(r'^_DEFAULT_RASTER_MODE = .*$', '_DEFAULT_RASTER_MODE = "balanced"', backend, flags=re.M)
                else:
                    backend, count = re.subn(r'^_FORWARD_PRESETS = .*$',
                        f'_FORWARD_PRESETS = {{"baseline": 0, "balanced": {flags}}}', backend, flags=re.M)
                    assert count == 1
            updates["gsplat/backend.py"] = backend.encode()
    else:
        updates = {"experiments/partial/"+name: value for name, value in source.items()}
    updates["experiments/archive.json"] = (json.dumps(metadata, indent=2)+"\n").encode()
    with tempfile.TemporaryDirectory(prefix="gi-history-") as directory:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory)/"index"))
        git("read-tree", BASE, env=env)
        if complete:
            old = git("ls-tree", "-r", "--name-only", BASE, "--", "gsplat").splitlines()
            if old: git("update-index", "--force-remove", "--stdin", env=env, data=("\n".join(old)+"\n").encode())
        entries = []
        for name, data in sorted(updates.items()):
            assert "\n" not in name and "\t" not in name
            key = digest(data)
            if key not in BLOBS: BLOBS[key] = git("hash-object", "-w", "--stdin", data=data)
            blob = BLOBS[key]
            entries.append(f"100644 {blob}\t{name}\n")
        git("update-index", "--index-info", env=env, data="".join(entries).encode())
        tree = git("write-tree", env=env)
        ref = "refs/heads/"+branch
        exists = subprocess.run(["git", "show-ref", "--verify", "--quiet", ref], cwd=ROOT).returncode == 0
        if exists:
            commit = git("rev-parse", ref)
            if git("rev-parse", commit+"^{tree}") != tree: raise ValueError("Existing archive differs: "+branch)
        else:
            commit = git("commit-tree", tree, "-p", BASE, data=("Preserve exploration: "+branch+"\n").encode())
            git("update-ref", ref, commit, "0"*40)
    return dict(**metadata, commit=commit, tree=tree)


def main():
    if subprocess.run(["git", "show-ref", "--verify", "--quiet", "refs/heads/archive/evidence"], cwd=ROOT).returncode == 0:
        print("History is consolidated in archive/evidence; raw snapshot branches will not be recreated.")
        return
    head = git("rev-parse", "HEAD")
    # Compare staged entries, not index stat-cache bytes: background git status
    # may refresh cached mtimes without changing any staged source content.
    index_hash = digest(git("ls-files", "--stage", "-z").encode())
    status = git("status", "--porcelain")
    inventory = json.loads((DATA/"source-inventory.json").read_text())
    rows = [dict(branch=BASE, commit=git("rev-parse", BASE), type="complete pre-restoration workspace")]
    for name in inventory["roots"]:
        root = ROOT/name
        slug = "-".join(root.relative_to(ROOT/"runs/performance").parts)
        rows.append(create("archive/"+slug, root,
            (root/"gsplat/native/dispatch.cpp").exists() and (root/"gaussianimage_cholesky.py").exists()))
        print("archived", rows[-1]["branch"], flush=True)
    rejected = ROOT/"runs/performance/metal-training-rejected-source"
    if rejected.exists(): rows.append(create("archive/rejected-bf16-all-partials", rejected, False))
    raster = {"gpu-all":1024, "ellipse":2048, "subgroup16":4096, "half-stage":8192, "cutoff":16384, "ballot":32768,
              "gpu-ellipse":3072, "gpu-subgroup":5120, "combo3":7168, "combo4":39936,
              "combo-half":15360, "combo-cutoff":23552, "combo-all":31744}
    for name, flags in raster.items():
        rows.append(create("explore/raster-"+name,
            ROOT/"runs/performance/raster-search-20261127/experiment-source-v2", True, dict(raster=flags)))
    forward = {"small":65536, "quad":131072, "exp2":262144, "batch32":524288,
               "pair":1048576, "pixel":2097152, "tight":4194304, "wide":8388608,
               "tight-batch32":4718592, "wide-batch32":8912896}
    for name, flags in forward.items():
        rows.append(create("explore/forward-"+name,
            ROOT/"runs/performance/forward-search-20261127/experiment-source-v3", True, dict(forward=flags)))
    covered = inventory["roots"]+["runs/performance/metal-training-rejected-source"]
    files = subprocess.check_output(["rg", "--files", "--hidden", "--no-ignore", "runs"], cwd=ROOT).decode().splitlines()
    loose = [p for p in files if Path(p).suffix in (".py", ".mm", ".inc", ".h", ".cpp", ".hpp", ".inl", ".metal", ".cu", ".cuh", ".sh", ".c", ".m")
             and "__pycache__" not in p and not any(p.startswith(r+"/") for r in covered)]
    groups = {}
    for name in loose:
        parts = Path(name).parts
        depth = 3 if parts[1] == "performance" else 2
        key = (parts[2] if depth == 3 else parts[1], str(Path(*parts[:depth])))
        groups.setdefault(key, []).append(str(Path(*parts[depth:])))
    for (group, folder), names in sorted(groups.items()):
        rows.append(create("archive/loose-"+group, ROOT/folder, False, file_names=names))
    for line in git("log", "--format=%H %s", head).splitlines():
        commit, subject = line.split(" ", 1)
        branch = "history/"+commit[:7]
        ref = "refs/heads/"+branch
        exists = subprocess.run(["git", "show-ref", "--verify", "--quiet", ref], cwd=ROOT).returncode == 0
        if exists: assert git("rev-parse", ref) == commit
        else: git("update-ref", ref, commit, "0"*40)
        rows.append(dict(branch=branch, commit=commit, subject=subject, type="original complete historical commit"))
    assert git("rev-parse", "HEAD") == head and digest(git("ls-files", "--stage", "-z").encode()) == index_hash
    assert git("status", "--porcelain") == status
    out = ROOT/"reports/exploration-branches-20261127.json"
    out.write_text(json.dumps(dict(base_archive=BASE, branches=rows, count=len(rows), loose_source_files=len(loose),
        partial_snapshots_preserved=True, checkout_and_real_index_unchanged=True,
        missing_sources="No reconstruction invented for pilot variants lacking source snapshots; their retained reports remain in the archive.",
        usage="git switch <branch>; inspect experiments/archive.json. Variant branches set balanced to the recorded flags; original_backend.py preserves unmodified bytes. These refs are local and have not been pushed."), indent=2)+"\n")
    print("Saved", len(rows), "branches to", out)


if __name__ == "__main__": main()
