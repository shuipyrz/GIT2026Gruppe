# GeoDienst 机器学习实验结果诊断

**范围：** 仅读取已有实验产物及 `label_mask_l1` 标注数据。未重新训练、未对 Test 重新推理，也未修改任何实验文件。预测分布仅从已保存的 Validation logits 或混淆矩阵还原。

## 1. 监督节点真实类别分布

| 类别 | Train | Validation | Test |
| --- | --- | --- | --- |
| L01 | 91 | 21 | 16 |
| L02 | 156 | 38 | 29 |
| L03 | 2 | 0 | 1 |
| L04 | 8 | 1 | 0 |
| L05 | 12 | 1 | 3 |
| L06 | 6 | 1 | 0 |
| L07 | 0 | 0 | 0 |
| L08 | 34 | 4 | 7 |
| L09 | 67 | 13 | 17 |
| L10 | 22 | 12 | 2 |
| L11 | 37 | 14 | 4 |
| L12 | 8 | 2 | 4 |
| L13 | 53 | 8 | 12 |
| L14 | 0 | 0 | 0 |
| L15 | 529 | 114 | 104 |
| L16 | 17 | 4 | 4 |
| L17 | 116 | 28 | 27 |

合计：Train 1158、Validation 261、Test 230 个监督节点。Train 中 L07、L14 为 0；L15 有 529 个，占 Train 的 45.7%。类别数从 0 到 529，明显不均衡；多个类别在 Train 中样本稀少（例如 L03 仅 2 个）。

## 2. Validation 预测类别分布

只统计 Validation 中 `label_mask_l1=True` 的节点。真实列用于对照。

| 类别 | 真实 Validation | Pure GNN | MLP-only | Staged Correction | Joint Training |
| --- | --- | --- | --- | --- | --- |
| L01 | 21 | 不可得 | 16 | 不可得 | 13 |
| L02 | 38 | 不可得 | 30 | 不可得 | 34 |
| L03 | 0 | 不可得 | 0 | 不可得 | 0 |
| L04 | 1 | 不可得 | 0 | 不可得 | 0 |
| L05 | 1 | 不可得 | 0 | 不可得 | 0 |
| L06 | 1 | 不可得 | 0 | 不可得 | 0 |
| L07 | 0 | 不可得 | 0 | 不可得 | 0 |
| L08 | 4 | 不可得 | 0 | 不可得 | 0 |
| L09 | 13 | 不可得 | 23 | 不可得 | 18 |
| L10 | 12 | 不可得 | 0 | 不可得 | 0 |
| L11 | 14 | 不可得 | 13 | 不可得 | 15 |
| L12 | 2 | 不可得 | 6 | 不可得 | 0 |
| L13 | 8 | 不可得 | 6 | 不可得 | 12 |
| L14 | 0 | 不可得 | 0 | 不可得 | 0 |
| L15 | 114 | 不可得 | 144 | 不可得 | 146 |
| L16 | 4 | 不可得 | 0 | 不可得 | 0 |
| L17 | 28 | 不可得 | 23 | 不可得 | 23 |

Pure GNN 未保存 Validation logits/混淆矩阵；Staged Correction 的 Validation 汇总只有 loss、accuracy、监督节点数，没有预测类别分布所需的 logits 或混淆矩阵，所以这两列不可得，没有通过再次推理补齐。MLP-only 使用已保存的 19 个 Validation logits 文件；Joint Training 使用已保存混淆矩阵的列和。两者都较多预测 L15（分别 144、146 个，真实为 114 个）；MLP-only 还较多预测 L09（23 个，真实为 13 个）。多项少数类预测数为 0。

## 3. Joint Training 训练过程

![Joint Training 训练与验证曲线](joint_training_curves.svg)

- Train Loss 从 2.8906 持续下降到 0.6155，100 轮严格递减。
- Validation Loss 有 8 次单轮上升，但整体下降；最低值 1.1011 出现在第 98 轮。最佳 Macro F1 所在第 87 轮的 Validation Loss 为 1.1529。
- Validation Macro F1 有波动，最高为第 87 轮的 0.2538；第 100 轮为 0.2395，较峰值低 0.0143。训练时未记录 Train Macro F1，故不推算。
- 最佳 F1 后出现一定回落，但 Validation Loss 并未同步恶化且仍在下降，最低点还晚于最佳 F1。可见后期验证 F1 退化，现有证据不足以判断为明显、严重的过拟合。
- 最佳 Validation Macro F1 与 Test Macro F1 相差 0.0993（0.2538 vs 0.1545），值得关注。单凭一次 Test 结果不能定位成因；类别稀疏及 Split 间差异也可能影响该差距。

## 4. 已有 Test 指标对比

| 模型 | Checkpoint epoch | Test Loss | Accuracy | Macro F1 | Weighted F1 | 监督节点数 |
| --- | --- | --- | --- | --- | --- | --- |
| Pure GNN | 83 | 1.2680 | 0.6826 | 0.2612 | 0.6373 | 230 |
| MLP-only | 247 | 1.2614 | 0.6217 | 0.1958 | 0.5653 | 230 |
| Staged Correction | 6 | 1.2600 | 0.6043 | 0.1865 | 0.5539 | 230 |
| Joint Training | 87 | 1.2969 | 0.6087 | 0.1545 | 0.5407 | 230 |

以上均为已有 Test 汇总文件中的指标；本次没有再次评估 Test，也没有用 Test 选择模型。Staged MLP + GNN Correction 与 Joint Training 是不同实验：前者以 OOF/Final MLP logits 分阶段训练，后者端到端联合更新 MLP 与 GNNCorrection。

## 5. 简要解释与结论

1. **当前模型是否存在明显的类别预测偏向？有。** 数据真实分布已高度不均衡，Train 中 L15 占 45.7%，且 L07/L14 没有训练样本。已有 Validation 预测中，MLP-only 和 Joint Training 也都过度预测 L15，并有少数类零预测。Pure/Staged 的 Validation 预测分布缺失，不能对这两者作同样判断。
2. **Joint Training 是否存在明显过拟合迹象？暂不能判为明显过拟合。** Train Loss 一直下降，Validation Loss 整体改善；最佳 Macro F1 之后虽有小幅回落，但 Validation Loss 继续下降。Train Macro F1 未记录，限制了训练/验证差距分析。
3. **目前是否有充分理由继续修改模型架构？暂时没有。** 数据类别稀疏（包括两个 Train 零样本类别）是更直接的性能限制；Joint 的 Validation–Test Macro F1 差距值得后续诊断，但目前不足以把问题归因于模型架构。
