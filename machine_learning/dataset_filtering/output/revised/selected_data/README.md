# 通过初筛的数据集

本目录包含 126 个通过初筛的 CSV 数据集副本。

VS Code 中的完整日常操作步骤见 [`工作流程使用说明.md`](../../../../工作流程使用说明.md)。

- `selected_dataset_manifest.csv` 只列出本目录中的合格数据集。
- 后续标注、特征提取和图构建应使用该 Manifest。
- 数据按 dataset_id 与原始 Manifest 对应；原始 CSV 保留在 dataset_discovery/output/validated_data/。
- 本步骤只复制文件，不计算特征或生成图。

## 后续步骤

在 Visual Studio Code 的项目根目录终端运行以下命令。如果筛选规则或原始 CSV 有变化，先重新筛选并整理合格 CSV：

```powershell
& .\.venv\Scripts\python.exe machine_learning\dataset_filtering\filter_datasets.py
& .\.venv\Scripts\python.exe machine_learning\dataset_filtering\prepare_selected_data.py
```

使用新版 L1/L2 体系标注（只读这 126 个 CSV）：

```powershell
& .\.venv\Scripts\python.exe -m machine_learning.semantic_annotation.v2.annotate_fields
```

候选表位于 `machine_learning/semantic_annotation/v2/output/semantic_annotation_candidates.csv`。当前为先跑通流程，构图时将 `SUGGESTED` 和 `REVIEW` 都作为可用标签；`UNLABELED` 节点保留，但 mask 关闭，不参与 loss。之后人工复核时，可按需修订标签并设为 `CONFIRMED`。复核后可运行以下命令更新确认标签表：

```powershell
& .\.venv\Scripts\python.exe -m machine_learning.semantic_annotation.v2.finalize_annotations
```

最终确认表为 `machine_learning/semantic_annotation/v2/output/semantic_annotation_final.csv`。

生成新版图：

```powershell
& .\.venv\Scripts\python.exe -m machine_learning.graph_assembly.assemble_graphs_v2
```

新版图写入 `machine_learning/graph_assembly/output_v2/`。脚本复用已有的节点特征、边特征和连接关系，不覆盖 `machine_learning/graph_assembly/output/` 中的旧图。

请始终使用这个筛选后的 Manifest；默认 Manifest 仍包含全部 166 个校验成功的数据集。

- 生成时间：2026-12-14T16:09:07+00:00
