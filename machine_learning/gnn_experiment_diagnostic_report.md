# GNN 项目实验诊断报告

审计日期：2026-12-16  
范围：只读检查现存训练产物与代码；未训练、未推理、未改动既有实验文件。

## 1. 实验文件定位结果

| 实验 | 实际目录 | 找到的关键文件 |
|---|---|---|
| Pure GNN（已预处理） | `machine_learning/models/training_runs/run_20261215T231306_202986Z/` | `final_evaluation.json`、`test_metrics_complete.json`、`training_config.json`、`epoch_history.csv`、`best_model.pt`、`preprocessing.json`、`preprocessing_audit.json` |
| MLP-only（400 epochs，最佳 epoch 247） | `machine_learning/models/mlp_final_runs/run_20261215T222744_636187Z/` | `training_config.json`、`training_history.json`、`validation_summary.json`、`test_summary.json`、`best_model.pt`、`prediction_summary.json`、`preprocessing.json`、`test_logits/`、`validation_logits/` |
| OOF MLP（best-selection） | `machine_learning/models/mlp_oof_runs/run_20261215T234544_465319Z/` | `oof_summary.json`、`fold_summary.json`、`fold_comparison.json`、`fold_manifest.csv`、`input_data_audit.json`、`fold_0..2/`、`oof_logits/` |
| GNN Correction（对应上述 OOF 和 MLP247） | `machine_learning/models/gnn_correction_runs/run_20261215T234745_232117Z/` | `training_config.json`、`training_history.json`、`validation_summary.json`、`test_summary.json`、`best_model.pt`、`input_data_audit.json` |
| OOF 训练代码 | `machine_learning/models/train_mlp_oof_best.py` | OOF 分折训练、预处理拟合、Validation checkpoint 选择及留出 fold 推理 |
| Correction 训练代码 | `machine_learning/models/train_gnn_correction.py` | Correction 训练、验证、checkpoint 选择及一次最终 Test 评估 |
| 标签名映射 | `machine_learning/graph_assembly/output_v2/graph_metadata.json` | `label_maps.l1_code_to_name` |

Pure GNN run 中没有名为 `test_summary.json` 的文件；其 Test 数据由 `final_evaluation.json` 与后补的 `test_metrics_complete.json` 提供。另发现不完整 OOF 目录 `machine_learning/models/mlp_oof_runs/run_20261215T234509_276498Z/`，没有完整 `oof_summary.json`，不作为有效结果纳入比较。

正式数据元数据对应 manifest SHA-256：`8c03880da54df43ffa3e18376fb2ff996534b57f536ed629dfac21f2e5cb60e1`。三者使用的正式 split 为 Train/Validation/Test = 88/19/19 Graph；Test 监督节点 230；类别映射 L01→0 至 L17→16。

## 2. 三个模型的总体 Test 指标

| 模型 | Best Epoch | Best Validation Loss | Test Loss | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Pure GNN（预处理） | 83 | 1.096189 | 1.268000 | 0.682609 | 0.261171 | 0.637280 |
| MLP-only（400 epochs） | 247 | 1.164002 | 1.261364 | 0.621739 | 0.195770 | 0.565312 |
| MLP + GNN Correction | 6 | 1.159698 | 1.260002 | 0.604348 | 0.186532 | 0.553900 |

Pure GNN `final_evaluation.json` 和 `test_metrics_complete.json` 中的 Test Loss 有约 3.5×10⁻⁸ 的数值差；Accuracy 相同。上表采用补齐了完整指标的 `test_metrics_complete.json`。此差异在显示精度内不影响结果，但原始值未被覆盖。

## 3. 逐类别 Test 指标

每格为 `Precision / Recall / F1 / Support`；类别名称来自项目的 L1 label map。固定类别空间为 L01–L17。Support 为 Test 真实标签计数，三模型一致。

| 类别 | Pure GNN P/R/F1/支持 | MLP-only P/R/F1/支持 | MLP + Correction P/R/F1/支持 |
|---|---|---|---|
| L01 Spatial & Geometric Information | 0.556 / 0.625 / 0.588 / 16 | 0.526 / 0.625 / 0.571 / 16 | 0.526 / 0.625 / 0.571 / 16 |
| L02 Feature Classification | 0.457 / 0.552 / 0.500 / 29 | 0.378 / 0.483 / 0.424 / 29 | 0.333 / 0.483 / 0.394 / 29 |
| L03 Land Use & Land Cover | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 | 0 / 0 / 0 / 1 |
| L04 Built Environment | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| L05 Transportation & Mobility | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 | 0 / 0 / 0 / 3 |
| L06 Population & Demographics | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| L07 Economy & Society | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| L08 Public Services & Infrastructure | 0 / 0 / 0 / 7 | 0 / 0 / 0 / 7 | 0 / 0 / 0 / 7 |
| L09 Administrative & Organizational Information | 0.600 / 0.353 / 0.444 / 17 | 1.000 / 0.118 / 0.211 / 17 | 1.000 / 0.118 / 0.211 / 17 |
| L10 Terrain & Geology | 1.000 / 0.500 / 0.667 / 2 | 0.500 / 0.500 / 0.500 / 2 | 0.333 / 0.500 / 0.400 / 2 |
| L11 Hydrology & Water Resources | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 4 |
| L12 Climate & Meteorology | 1.000 / 0.250 / 0.400 / 4 | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 4 |
| L13 Environment & Ecology | 0.333 / 0.167 / 0.222 / 12 | 0 / 0 / 0 / 12 | 0 / 0 / 0 / 12 |
| L14 Remote Sensing & Derived Products | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| L15 Identity & Descriptive Information | 0.769 / 0.962 / 0.855 / 104 | 0.683 / 0.913 / 0.782 / 104 | 0.689 / 0.875 / 0.771 / 104 |
| L16 Data Metadata & Quality | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 4 | 0 / 0 / 0 / 4 |
| L17 Temporal Information | 0.750 / 0.778 / 0.764 / 27 | 0.913 / 0.778 / 0.840 / 27 | 0.875 / 0.778 / 0.824 / 27 |

三模型的 Test graph 数量、监督节点数、L1 顺序和 mask 规则相符。MLP 和 Correction 的报告均只在 `label_mask_l1=True` 节点上计算；固定17类空间，未出现类别的 F1 记为0，Loss 由原始 logits 的 Cross Entropy 得出。Pure 的 `test_metrics_complete.json` 明确记录相同协议。类别 L04、L06、L07、L14 在 Test 无真实支持，按固定 label space 显示 Support=0、F1=0。

## 4. OOF 实现审计

### 分组、拟合和覆盖

有效 run 为 `run_20261215T234544_465319Z`，固定 fold manifest 与先前确定的 GroupKFold manifest 一致，manifest SHA-256 为 `07ea9b6b23992fdb2d2c776d9970c8a67ffa4923bc6d4d8db4497ac54b802c33`。分组键按 `series_group_id` 非空时取其值，否则取 `group_id`。审计记录显示 group/series 无跨 fit/held-out 交集；未拆分同一分组。

| Fold | 拟合 Graph | 留出 Graph | 拟合 Group | 留出 Group | best epoch | Best Validation Loss | 停止 epoch | 预处理 fit 行数 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 58 | 30 | 40 | 17 | 214 | 1.269728 | 244 | 914 |
| 1 | 59 | 29 | 35 | 22 | 217 | 1.273849 | 247 | 655 |
| 2 | 59 | 29 | 39 | 18 | 203 | 1.255261 | 233 | 865 |

`oof_summary.json` 记录 88/88 Graph 预测完成、无遗漏或重复，共 88 logits 文件、1,158 个监督节点。`input_data_audit.json` 的状态为 passed；正式 manifest 哈希、固定 fold manifest 哈希及图数据一致性检查均通过。

### Best Epoch 是否使用 held-out 标签

读取 `machine_learning/models/train_mlp_oof_best.py`：

- `run_oof_best()` 在约第66行开始；固定 fold manifest 由既有 `base._load_or_create_fold_manifest` 读取（约第110行）。
- 按 fit/held-out graph 和 group 切分及交集检查在约第182–188行；预处理器仅用 `fit_graphs` 调用 `fit_parameters()`（约第191行）。
- 每轮 Validation loss 计算约第244行，best checkpoint 更新逻辑从约第256行开始；该选择集是正式 Validation split，不是当前 held-out fold。
- 当前 held-out fold logits 在约第313行生成；覆盖、重复和遗漏检查约第333行及第391–401行。
- held-out fold 的标签计数用于结果摘要（约第337–369行），不是训练、early stopping 或 checkpoint selection 的依据。

因此，代码未使用该 held-out fold 的标签选择其 MLP checkpoint；每折仍然使用同一正式 Validation split 进行模型选择。这避免了直接用留出 Fold 标签挑 checkpoint，但 Validation 被三个 MLP folds 和后续 Correction 反复用于选择，存在验证集重复使用、间接适配的风险。每折预处理只由对应 fit Graph 拟合，留出 fold 仅 transform。Train OOF 使用 fold 模型预测；Validation/Test logits 则来自 Final MLP。

## 5. Final MLP 版本及 logits 对应关系

Correction 的 `training_config.json` / `input_data_audit.json` 指向：

- OOF run：`run_20261215T234544_465319Z`。
- Final MLP run：`run_20261215T222744_636187Z`，400 最大 epochs 训练、best epoch 247，best Validation Loss 1.1640024185；Correction 使用其 `best_model.pt` 所生成的 Validation/Test logits。
- Final MLP `prediction_summary.json` 记录 Validation 19 Graph、Test 19 Graph、全节点 logits、每图 `(N,17)`、float32、未做 softmax。
- Correction 输入审计通过 dataset_id/split、节点数、维度、有限值、fold_id、图结构来源及节点顺序一致性检查。Train 对应 OOF logits，Validation/Test 对应 Final MLP logits。

由此，Correction 使用的是 MLP-only 400 epochs run 的 epoch247 最佳 checkpoint 产出的 val/test logits，不是此前固定100轮或其他 MLP run。映射依据 summary 中的 dataset_id，而非假定文件顺序；审计结果确认 logits 与 GraphSample 节点索引对应。

## 6. GNN Correction 训练过程分析

Correction run `run_20261215T234745_232117Z` 使用现有 GNNCorrection，Best Epoch=6，最低 Validation Loss=1.1596976949；固定训练200 epoch，没有 Early Stopping。参数配置为 Adam、lr=0.001、Cross Entropy、seed 20261215；参数量28,383。

| Epoch | Train Loss | Validation Loss | Train Accuracy | Validation Accuracy |
|---:|---:|---:|---:|---:|
| 1 | 4.311556 | 1.162819 | 0.612263 | 0.693487 |
| 6（最佳） | — | 1.159698 | — | 0.693487 |
| 50 | 3.875568 | 1.229026 | — | — |
| 100 | 3.424229 | 1.413865 | — | — |
| 200 | 2.943505 | 1.957360 | 0.979275 | 0.655172 |

完整逐 epoch 记录位于 `training_history.json`。代码 `train_gnn_correction.py` 中 `_train_epoch()`（约第329行起）对各 Graph 的监督节点 CE 求和，除以整个 Train split 监督节点总数后累积梯度，每 epoch 更新一次（约第351–358行）；`_evaluate_split()`（约第256行起）使用相同的按监督节点总数归一化的 CE 均值。因此 Train/Validation 的损失归一化方式一致。主训练循环固定到配置轮数（约第648行），按验证损失保存 best checkpoint（约第653行），Test 在训练完成后单独评估一次（约第726行）。验证阶段不更新参数，Test 不参与选择。

Train Loss 从4.3116降至2.9435，Train Accuracy 升至0.9793；Validation Loss 在 epoch6 最低，随后升至1.9574，Validation Accuracy 从约0.6935降至0.6552。这是明显的训练/验证分离和过拟合迹象。需谨慎解释绝对 gap：Train 输入是多个 fold MLP 产生的 OOF logits，而 Validation 输入是 Final MLP epoch247 logits，两者来源分布可能不同。

## 7. 已发现的问题和需要注意的事项

1. OOF 模型选择使用正式 Validation 标签（而非 held-out fold 标签）；虽然不构成 held-out 标签直接泄漏，但同一 Validation 被多次用于选择，结果可能对该验证集适配。
2. Correction 的训练输入 OOF logits 与 Validation/Test 的 Final MLP logits 来自不同的 MLP 训练来源，训练与验证输入分布未必完全一致；这也会影响 loss gap 的解释。
3. Correction 在 epoch6 即取得最低 Validation Loss，之后验证损失持续总体恶化，且训练损失继续下降，提示过拟合；正式选用的 best checkpoint 是 epoch6。
4. Pure GNN 两份已保存 Test Loss 原始精度略有差异（约3.5e-8）；Accuracy 完全一致。
5. 有一个不完整的 OOF run 目录 `run_20261215T234509_276498Z`，因缺少完整摘要而排除；有效 run 明确是 `run_20261215T234544_465319Z`。
6. Test 上 MLP+Correction 的 Macro/Weighted F1 和 Accuracy 均低于 Pure GNN，也低于该 MLP-only run；这是现有单次结果的描述，不代表统计显著性或因果结论。

## 8. 尚无法确认的信息

- 当前目录中未找到 Pure GNN 专名 `test_summary.json`；等价 Test 指标来自 `final_evaluation.json` 和 `test_metrics_complete.json`。
- 本次只读汇总，不重跑评估；未独立复算三个模型的节点级预测。指标及一致性依据已有 summary、audit 和训练代码。
- 未进行显著性检验或重复随机种子实验，不能据此判断差异的统计显著性。
- 本报告不验证历史结果文件在本次审计前后的文件系统级字节哈希；仅引用各 run 内记录的数据/manifest 哈希和审计状态。
