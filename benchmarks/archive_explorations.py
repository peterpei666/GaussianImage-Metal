"""Create archival refs with a temporary Git index; never check out or reset files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args, env=None, data=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, env=env, input=data).decode().strip()


def snapshot(manifest, branch):
    if not branch.startswith(("archive/", "explore/", "history/")):
        raise ValueError("Archive branches must use archive/, explore/ or history/")
    git("check-ref-format", "refs/heads/"+branch)
    if subprocess.run(["git", "show-ref", "--verify", "--quiet", "refs/heads/"+branch], cwd=ROOT).returncode == 0:
        raise ValueError("Ref already exists: "+branch)
    head = git("rev-parse", "HEAD")
    if head != manifest["base_commit"]:
        raise ValueError("HEAD differs from the reviewed manifest")
    index_path = ROOT/git("rev-parse", "--git-path", "index")
    index_hash = hashlib.sha256(index_path.read_bytes()).hexdigest()
    for item in manifest["files"]:
        if hashlib.sha256((ROOT/item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Source changed since inventory: "+item["path"])
    with tempfile.TemporaryDirectory(prefix="gi-archive-") as directory:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(directory)/"index"))
        git("read-tree", head, env=env)
        for item in manifest["files"]:
            path = ROOT/item["path"]
            blob = git("hash-object", "-w", "--", item["path"])
            mode = "100755" if path.stat().st_mode & 0o111 else "100644"
            git("update-index", "--add", "--cacheinfo", mode, blob, item["path"], env=env)
        tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-p", head,
                     data=b"Archive reviewed exploration source inventory without changing the checkout\n")
        git("update-ref", "refs/heads/"+branch, commit, "0"*40)
    assert git("rev-parse", "HEAD") == head
    assert hashlib.sha256(index_path.read_bytes()).hexdigest() == index_hash
    for item in manifest["files"]:
        assert hashlib.sha256((ROOT/item["path"]).read_bytes()).hexdigest() == item["sha256"]
    return dict(branch=branch, commit=commit, files=len(manifest["files"]),
                head_unchanged=True, real_index_unchanged=True, inventoried_files_unchanged=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = snapshot(json.loads(args.manifest.read_text()), args.branch)
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))
