# archive/evidence

[English](README.md) | [简体中文](README.zh-CN.md)

文档日期：2026-11-29。记录的源码提交：`d3e6b22b311711183adceed248eb967dbf08459a`。

## 设计与用途

证据归档，不是可运行模型分支。将 51 个历史引用集中保留为归档父提交，98 份松散/部分证据按组放入 evidence/，catalog.json 映射原分支、提交与来源。缺失源码不补造。

## 查看与结果

无需安装模型依赖；归档没有独立训练/FPS 结果。查看目录后，按 catalog.json 中的提交和路径读取历史源码；部分快照不能声称可运行。

```sh
git show archive/evidence:catalog.json
git ls-tree --name-only archive/evidence:evidence
# Substitute a commit and path from catalog.json:
# git show COMMIT:PATH
```

## 证据与限制

数值摘录与来源路径见 [results.json](results.json)。本文仅整理既有记录，没有重新训练或宣称跨硬件等价；同步完整前向、GPU 批次和训练循环边界分别解释，RSS 与 Metal 量不可相加。
