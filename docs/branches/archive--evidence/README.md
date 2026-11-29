# archive/evidence

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `d3e6b22b311711183adceed248eb967dbf08459a`.

## Design and purpose

An evidence archive rather than a runnable model branch. It retains 51 historical references through archive parents and groups 98 loose/partial evidence files under evidence/. catalog.json maps original branches, commits and sources. Missing implementations are not reconstructed.

## Inspection and results

No model dependency installation is needed. The archive has no independent training/FPS result. Inspect the catalog, then read historical source by the recorded commit/path; partial snapshots are not claimed runnable.

```sh
git show archive/evidence:catalog.json
git ls-tree --name-only archive/evidence:evidence
# Substitute a commit and path from catalog.json:
# git show COMMIT:PATH
```

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.
