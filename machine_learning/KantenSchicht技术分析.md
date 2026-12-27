# GNN2 `KantenSchicht` 技术分析

本报告基于参考副本 `machine_learning/_external_reference/GNN2/` 的实际代码，只做阅读分析，没有修改参考项目或实现模型。

## 1. 实际计算流程

`KantenSchicht.forward(h, edge_index, edge_attr)` 中，`h` 形状为 `(N,H)`，`edge_index` 为 `(2,E)`，`edge_attr` 为 `(E,6)`。代码将第一行解释为 source，第二行为 target。对于每条有向边 `s→t`：

### 消息生成

```text
m(s,t) = ReLU(Linear_message([h_s, e_st]))
```

- 消息输入是源节点隐藏状态 `h_s` 与边特征 `e_st` 的拼接，维度 `H+6`。
- 消息网络实际只有一个 `Linear(H+6, H)` 和 ReLU；这里没有多层 MLP。
- 输出消息是 H 维。
- 目标节点 `h_t` 不参与消息生成。

### 门控

```text
a(s,t) = Sigmoid(Linear_gate([h_s, h_t, e_st]))
```

- 门控输入同时包含源节点、目标节点和边属性，维度 `2H+6`。
- 门控网络是单个 `Linear(2H+6, 1)` 加 Sigmoid，输出每条边一个标量，范围为 (0,1)。
- 标量会广播到 H 个消息通道，与消息逐元素相乘：`a(s,t) * m(s,t)`。
- 较小的门值会降低该边所有消息通道的贡献。因此它可以学习抑制边，但代码没有显式阈值、稀疏化或 Top-K 筛边。
- 代码没有对同一目标收到的门值做 softmax；不同边的门值不构成和为 1 的注意力分布。

### 消息聚合

```text
sum_t = Σ_{s→t} a(s,t) * m(s,t)
degree_t = 入射边数量
mean_t = sum_t / max(degree_t, 1)
```

代码用 `index_add(0, target, ...)` 将每条边的门控消息累加到目标节点，用相同方式统计目标节点入度，再除以入度。由此可知它是**按入度做 Mean 归一化的门控求和**，不是纯 Sum；归一化分母是边数量，而不是门值之和。

### 节点更新

```text
u_t = Linear_update([h_t, mean_t])
h'_t = ReLU(LayerNorm(h_t + u_t))
```

- 当前节点状态与聚合消息拼接后输入 `Linear(2H,H)`。
- 随后将线性更新结果加回原状态，构成残差连接；LayerNorm 和 ReLU 按此顺序作用于残差和。
- 输入、输出节点隐藏维度均为 H。
- 目标节点状态既进入门控，也通过更新输入和残差路径保留自身信息。
- `KantenSchicht` 本身没有 Dropout、softmax attention、自环添加或单独的边筛除操作。

## 2. 多层堆叠与 GNN2 当前用法

`Graphmodell` 通过 `nn.ModuleList` 重复构造 `KantenSchicht`。所有层的输入输出隐藏宽度均为 H。当前训练配置在 `trainieren.py` 中设为 `hidden=64, layers=2`，所以实际堆叠两层。

需要区分：该参考实现不是纯 GNN。`Graphmodell` 先把第一阶段 MLP 的 K 类 logits 映射到 H 维，再经过两层 `KantenSchicht`，最后通过线性层得到 K 维 correction 并加回初始 logits。也就是说它的图传播输入不是 412 维原始特征。

## 3. 与项目 A 的适配

### 可复用的计算逻辑

- `edge_index` 的 source/target 消息方向与项目 A 有向边张量格式兼容。
- 将源隐藏状态与 6 维 `edge_attr` 拼接生成消息的做法可沿用。
- 由源、目标隐藏状态和边属性产生逐边标量 gate 的逻辑可沿用。
- 按 target 聚合、按入度归一化、残差更新、LayerNorm 和 ReLU 都可作为首个纯 GNN 的候选核心层。

### 需要适配的入口和输出

- 隐藏层输入应从原始 `x (N,412)` 投影到 H 维，再送入 `KantenSchicht`。这里的输入投影是图模型内部维度适配，不是一个独立预训练的 MLP 分类器。
- 输出应由图传播后的每节点隐藏状态直接映射到 17 个 L1 logits。
- 纯 GNN 不应使用参考模型的“初始 MLP logits + GNN 修正量”路径，否则就不符合本次纯 GNN 定义。
- 对 loss 使用 `label_mask_l1`，但这一点不属于 `KantenSchicht` 本身；图层代码没有标签或 loss 处理逻辑。

## 4. Fully Connected Graph 的适配性

该层可接收项目 A 的 Fully Connected 有向图；代码没有邻居采样或稀疏邻接假设。项目 A 对每一对不同节点都建立双向边，不含自环，每个节点入度为 `N-1`，所以层内的 degree mean 对同一图内各节点使用相同分母。边属性来自项目 A 已有的语义相似度、Pearson 相关性与有效位、字段类型配对特征。

没有发现与 Fully Connected Graph 直接冲突的操作。但全连接意味着每个节点每层都接收该图所有其他字段的消息；门控只能连续缩小贡献，并不能硬删除无关边。边门值没有 softmax 归一化，固定 degree mean 会在低门值整体出现时同步压小聚合消息。残差路径能保留节点本身状态，减少节点信息被邻居聚合完全覆盖的风险。

## 5. 针对首个纯 GNN 的建议

- **层数：建议先用 2 层 `KantenSchicht`。** 这是 GNN2 已实际使用的深度，能够让每个节点先后融合两轮全图字段信息。由于当前每层已看到全部其他字段，继续增加层数没有明显必要，且会增加图内过度平滑风险。首轮不建议超过 2 层。
- **保留门控：建议保留。** 完全连接图中的所有节点对并非都同等相关，gate 可以利用目标节点和边属性调节邻居贡献；不过它只是软抑制，不能保证边被屏蔽。
- **保留残差：建议保留。** 它为 412 维特征投影后的节点表示提供跨层直接路径，尤其在全连接聚合场景下有助于保留节点自身语义。
- **保留 LayerNorm：建议首版保留。** 隐藏状态经历全连接聚合及残差变换，LayerNorm 可稳定每节点表示尺度。层数少时没有理由先移除它。
- **隐藏维度：64 可作为参考起点。** 参考训练明确使用 64，但这不是由 `KantenSchicht` 必然要求；纯 GNN 输入由 412 投影至 64，分类头输出 17 维。

以上是单一首版结构建议，不代表已经实现或训练，也不替代后续验证结果。

## 6. 主要技术风险

1. **全连接带来的过平滑**：每层节点都整合全部字段；两层是保守起点，但仍可能让节点表示变得相似。
2. **图大小影响聚合尺度**：degree 除数随字段节点数 N 变化；平均操作控制边数量增长，但不同规模 Graph 的消息统计仍可能不同。
3. **门控不是归一化注意力**：gate 独立取值，不保证各邻边权重和为 1；其值可共同偏小或偏大（上限趋近 1）。
4. **相似信息重复**：412D 节点特征含 384D 字段名 embedding，边特征又含 embedding 余弦相似度；同类语义信息同时出现在节点和边输入中，模型可能重复依赖这部分信息。
5. **特征预处理需明确**：参考项目 `vorverarbeitung.py` 会对训练统计量拟合变换及 embedding 归一化；将原始 412D 送入模型时，应确保特征尺度适合优化，并只用 Train 拟合任何数据驱动的变换。这是输入管线问题，不是 `KantenSchicht` 中已有功能。
6. **输入语义不同**：参考图模型传播的是 MLP logits，而纯 GNN 传播的是原始特征投影后的隐状态。消息层计算可以借用，但原模型整体不能直接复用。

## 结论

**GNN2 的边条件门控消息传递层适合作为我们纯 GNN 模型的核心结构，但需要适配输入投影和 17 类输出头。** 它的边条件消息、目标感知标量门、均值聚合、残差及 LayerNorm 与现有 `(N,412)` 节点特征、`(E,6)` 边特征兼容；建议首版采用 64 维隐藏状态和 2 层传播。GNN2 原有的 MLP-logits 输入及 logits correction 输出不应纳入纯 GNN。

## 代码依据

- 参考消息层与 Graphmodell：[netzwerk.py](_external_reference/GNN2/machine_learning/zweistufig/netzwerk.py#L15)
- 两层训练配置：[trainieren.py](_external_reference/GNN2/machine_learning/zweistufig/trainieren.py#L105)
- 项目 A 的边特征定义：[edge_extraction.py](edge_features/edge_extraction.py#L15)
- 项目 A 的节点特征定义：[feature_extraction.py](feature_extraction/feature_extraction.py#L14)
