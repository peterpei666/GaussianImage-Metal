"""Consolidate historical evidence without merging experimental runtime code."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args, data=None, env=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=data, env=env)


def main():
    catalog_path = ROOT/"reports/exploration-branches-20261127.json"
    catalog = json.loads(catalog_path.read_text())
    refs = dict(line.split() for line in git("for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads").decode().splitlines())
    if "archive/evidence" in refs:
        raise ValueError("Evidence archive already exists; refusing to rewrite it")
    assert git("branch", "--show-current").decode().strip() == "main"
    head = refs["main"]
    staged = git("ls-files", "--stage", "-z")
    keep = {n: c for n, c in refs.items() if n == "main" or n.startswith("explore/")}
    removed = {n: c for n, c in refs.items() if n not in keep}
    assert len(removed) == 51 and len(keep) == 25
    records = {r["branch"]: r for r in catalog["branches"]}
    updates = {}
    for name, commit in removed.items():
        for line in git("ls-tree", "-r", commit, "--", "experiments/partial").decode().splitlines():
            _, path = line.split("\t", 1)
            content = git("show", commit+":"+path)
            relative = path.removeprefix("experiments/partial/")
            updates["evidence/"+name+"/"+relative] = content
    assert len(updates) == 98  # 76 loose scripts/kernels plus 22 partial source files.
    manifest = dict(original_catalog=catalog, archived_refs=removed, retained_refs=keep,
        evidence_files={p: hashlib.sha256(v).hexdigest() for p, v in updates.items()},
        retrieval="git show <archived commit>:<original path>; or inspect evidence/<old branch>/",
        runtime_code_merged=False)
    updates["catalog.json"] = (json.dumps(manifest, indent=2)+"\n").encode()
    updates["README.txt"] = b"Historical source commits are retained as parents of this archive.\nSee catalog.json for original branch names, commit IDs and source locations.\nLoose and partial sources are grouped under evidence/.\nUse: git show COMMIT:PATH\nThis is a data archive, not a runnable model branch.\n"
    with tempfile.TemporaryDirectory(prefix="gi-consolidate-") as directory:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory)/"index"))
        git("read-tree", "--empty", env=env)
        entries = []
        for name, data in sorted(updates.items()):
            blob = git("hash-object", "-w", "--stdin", data=data).decode().strip()
            entries.append(f"100644 {blob}\t{name}\n")
        git("update-index", "--index-info", data="".join(entries).encode(), env=env)
        tree = git("write-tree", env=env).decode().strip()
        parents = [part for commit in dict.fromkeys(removed.values()) for part in ("-p", commit)]
        commit = git("commit-tree", tree, *parents,
                     data=b"Consolidate historical snapshots and loose evidence; retain all original commits\n").decode().strip()
    for old in removed.values():
        subprocess.run(["git", "merge-base", "--is-ancestor", old, commit], cwd=ROOT, check=True)
    for name, data in updates.items(): assert git("show", commit+":"+name) == data
    transaction = ["start", "create refs/heads/archive/evidence "+commit]
    transaction += ["delete refs/heads/"+name+" "+old for name, old in removed.items()]
    transaction += ["prepare", "commit"]
    git("update-ref", "--stdin", data=("\n".join(transaction)+"\n").encode())
    assert git("rev-parse", "HEAD").decode().strip() == head
    assert git("ls-files", "--stage", "-z") == staged
    kept_records = [records[n] for n in keep if n != "main"]
    archive = dict(branch="archive/evidence", commit=commit, type="consolidated evidence only",
                   archived_ref_count=len(removed), evidence_file_count=len(manifest["evidence_files"]))
    catalog.update(branches=kept_records+[archive], count=len(kept_records)+1,
        consolidated_archive=archive, archived_refs=removed,
        usage="Explore branches remain runnable historical candidates. archive/evidence contains catalog.json and grouped evidence; all removed branch commits remain reachable as archive parents.")
    catalog_path.write_text(json.dumps(catalog, indent=2)+"\n")
    result = dict(branches_before=len(refs), branches_after=len(keep)+1,
        retained_exploration_branches=len(kept_records), removed_redundant_or_evidence_refs=len(removed),
        archived_commit=commit, evidence_files=len(manifest["evidence_files"]),
        all_original_commits_reachable=True, all_evidence_verified=True,
        main_head_and_staging_unchanged=True, benchmark_plan_changed=False)
    (ROOT/"reports/branch-consolidation-20261127.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))


if __name__ == "__main__": main()
