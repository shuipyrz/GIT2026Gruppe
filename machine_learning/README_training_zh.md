# GeoDienst 四模型训练指南

本指南面向首次接手项目的队友。使用已生成的 224 张 Graph 和固定划分训练四种模型。训练入口会自动完成分阶段模型的三折 OOF、Final MLP、Correction 以及各模型评价。

## 1. 准备环境

在 VS Code 或 Visual Studio 中打开仓库根目录 `GIT2026Gruppe`，打开 PowerShell 终端。以下命令均从根目录运行。

首次安装可使用 Python 3.14。项目现有环境记录为 Python 3.14.4，依赖版本列在 `machine_learning/requirements-training.txt`。在 Windows 上执行

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r machine_learning/requirements-training.txt
```

已有可用的 `.venv` 可以跳过创建步骤。若没有 Python 3.14，请先安装它，或在兼容的 Python 环境中安装依赖。首次安装需要网络。

## 2. 准备已有数据

### 2.1 转换后的 CSV 属性表

224 个数据集的 CSV 已保存在两个固定目录中，目前没有合并到同一个 CSV 目录。

| 数据 | CSV 目录 | 对应清单 |
|---|---|---|
| 原有 126 个 | `machine_learning/dataset_filtering/output/revised/selected_data/` | 同目录的 `selected_dataset_manifest.csv` |
| 新增 98 个 | `machine_learning/dataset_discovery/output/targeted_collection_v1/data/` | `machine_learning/dataset_discovery/output/targeted_collection_v1/selected_dataset_manifest.csv` |

清单中的 `file_path` 给出每个数据集的 CSV 路径。每个数据集对应一个属性 CSV，文件名使用 `dataset_id`。这些表用于特征提取和构图，可供队友查看数据来源。

### 2.2 训练用 Graph

224 张 Graph 统一位于 `machine_learning/graph_assembly/output_verified_224/`。
其中 `samples/*.npz` 保存每张图的节点、边、特征和标签，`graph_manifest.csv` 的 `sample_file` 指向对应文件，`graph_metadata.json` 保存图元数据和标签映射。

四模型训练直接读取此 Graph 目录和下面的固定划分。训练时无需重新读取 CSV 构图。

### 2.3 固定划分

训练脚本从以下位置读取数据，目录结构需保持完整。

| 路径 | 用途 |
|---|---|
| `machine_learning/graph_assembly/output_verified_224/` | `graph_metadata.json`、`samples/*.npz` 等 Graph 数据和标签映射 |
| `machine_learning/graph_split_analysis/verified_224/graph_split_manifest.csv` | 固定 Training、Validation、Test 划分 |
| `machine_learning/graph_split_analysis/verified_224/graph_groups.csv` | 系列分组，供划分及 OOF 防止跨组泄露 |

已有 Graph 中包含 412 维节点特征、6 维边特征、最终标签和监督 mask。训练直接读取这些文件。数据发现、下载、LLM 标注和构图的历史记录可用于追溯，运行训练时无需重复执行，也无需 DeepSeek API 密钥。

**分享仓库前请检查上述文件已随仓库提供。** 本地未提交的文件不会自动出现在 GitHub。若 Graph 文件较大，可通过团队认可的数据存储或 Git LFS 提供，下载后放回上述路径。不要提交 `.env`、API 密钥或 `.venv`。请遵守数据来源的许可条件。

## 3. 运行训练

先查看帮助，确认依赖可导入

```powershell
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_224 --help
```

启动四模型训练，使用新的输出目录

```powershell
$run = "machine_learning/models/verified_224_runs/manual_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_224 --run-dir $run
```

这条命令会真正训练模型，使用 CPU，运行时间取决于电脑性能。终端出现 `Training complete` 后才表示完成。请为每次运行选择不同目录。

统一入口依次处理 Pure MLP、Pure GNN、分阶段 MLP + GNN Correction 和联合训练 MLP + GNN Joint。模型结构位于 `machine_learning/models/mlp_gnn.py` 和 `pure_gnn.py`，训练逻辑与固定数据路径位于 `train_verified_224.py`。

### 单独训练任一模型

```powershell
# Pure MLP
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_single --model pure_mlp

# Pure GNN
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_single --model pure_gnn

# 分阶段 MLP + GNN Correction
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_single --model staged_correction

# 联合训练 MLP + GNN
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_single --model joint
```

每条命令独立运行。入口复用同一套 224 Graph、固定划分、预处理和训练函数。分阶段 Correction 会自动训练所需的三折 OOF MLP 和 Final MLP。其他三个入口只训练所选模型。

可先检查输入而不训练或写入结果

```powershell
.\.venv\Scripts\python.exe -m machine_learning.models.train_verified_single --model pure_gnn --check-only
```

默认在 `machine_learning/models/verified_224_runs/` 下创建带模型名称和时间的新目录。可用 `--run-dir` 指定新目录。已有的 `train_verified_pure_gnn` 入口仍可使用。

## 4. 查看结果

```powershell
Get-Content "$run/metrics_summary.csv"
Get-Content "$run/pure_gnn/complete.json"
Get-Content "$run/pure_gnn/test_metrics.json"
```

各模型子目录保存 `best_model.pt`、`training_history.csv`、`validation_metrics.json`、`test_metrics.json`、逐类指标和混淆矩阵。`oof/` 保存分组折清单及 OOF 结果。`metrics_summary.csv` 汇总四模型指标。

训练使用固定分组划分，预处理参数仅在训练数据上拟合。Validation 用于选择 checkpoint，Test 用于最终评价。L14 保留在语义体系中，本轮没有监督样本，模型使用 16 类内部索引。

## 5. 常见问题

- 找不到模块：确认终端位于仓库根目录，并使用上面的虚拟环境 Python。
- 缺少 Graph 或 manifest：核对第 2 节的文件已完整下载，尤其是 `samples/` 中的 NPZ 文件。
- 缺少依赖：用同一个 Python 执行 `-m pip install -r machine_learning/requirements-training.txt`。
- 运行很慢：默认使用 CPU，三折 OOF 会额外训练 MLP。可观察终端输出和运行目录。
- 中断后重跑：保留原运行目录并使用同一配置；脚本会复用已完成阶段。若要从头训练，请换一个新目录。

已有实验报告位于 `machine_learning/experiment_documentation/verified_224_run_20261226T220758/report.md`。
