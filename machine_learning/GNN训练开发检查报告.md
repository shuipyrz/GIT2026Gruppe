# GNN 训练开发检查报告

检查范围：项目 A 当前工作区中的新版图与标注产物，以及 `machine_learning/_external_reference/GNN2/` 下的只读参考代码。本次仅检查并制定方案，没有修改项目代码，也没有启动训练。

## 结论标记

- **已确认**：由当前代码、配置或产物直接验证。
- **建议/待确认**：训练开发决策，或当前文件不足以确认的事项。

## 1. 项目 A：数据结构与标签接口

### 图文件与映射

**已确认**：新版产物位于 `machine_learning/graph_assembly/output_v2/`，元数据记录 126 个 Graph。每个数据集单独对应一个 Graph；节点按源 CSV 的字段列顺序排列。`graph_metadata.json` 保存 `field_names`、`feature_names`、`field_types`、样本路径以及源图关联信息，`assemble_graphs_v2.py` 还会校验 CSV 表头与缓存图节点顺序一致。因此节点索引到字段的映射是 `field_names[node_index]`，不能按标签表行顺序猜测。

**已确认**：实际抽查 `.npz` 包含：

| 键 | 形状/类型 | 用途 |
|---|---|---|
| `x` | `(N, 412)` float32 | 节点特征 |
| `edge_index` | `(2, E)` int64 | 有向源/目标节点索引 |
| `edge_attr` | `(E, 6)` float32 | 与边列逐行对应的属性 |
| `y_l1`, `y_l2` | `(N,)` int64 | L1、L2 类别索引；无标签为 -1 |
| `label_mask`, `label_mask_l1`, `label_mask_l2` | `(N,)` bool | 对应层级的训练有效掩码 |
| `review_status` | `(N,)` Unicode | `SUGGESTED`、`REVIEW`、`UNLABELED` 等状态 |
| `annotation_method` | `(N,)` Unicode | 标注方法 |
| `confidence` | `(N,)` float32 | 置信度，缺失为 NaN |

`edge_index[:, k]` 与 `edge_attr[k, :]` 配对。项目 A 的构边代码按每个无序节点对连续写入 `(i,j)`、`(j,i)`，两向属性相同。N 个字段的完全连接有向图边数为 `N*(N-1)`，不含自环。具体某个小样本抽查为 9 个节点、72 条边。

### 412 维节点特征

**已确认**：`feature_extraction.py` 中特征顺序为：

1. 384 维字段名多语种句向量：`name_embedding_000..383`，模型配置为 `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`。
2. 5 维类型 one-hot：integer、float、string、boolean、datetime。
3. 3 维通用统计量：missing ratio、unique ratio、number of values。
4. 7 维数值统计：mean、std、min、max、q25、q50、q75。
5. 3 维文本统计：mean length、max length、mean word count。
6. 10 维适用性标记：7 个数值统计与 3 个文本统计各自的 applicability 位。

维度合计 384+5+3+7+3+10=412。配置和元数据中的名字序列可以用于训练加载时的严格 schema/order 校验。

### 6 维边特征

**已确认**：`edge_extraction.py` 顺序为 `semantic_similarity`、`pearson_correlation`、`correlation_validity`、`type_num_num`、`type_num_text`、`type_text_text`。语义相似度是前 384 维字段名 embedding 的余弦相似度；Pearson 仅对数值字段计算，无法计算时相关系数写 0 且 validity 为 0；后三项是字段类型配对指示位。类型不属于三种已列配对的组合会得到全零配对位。

### 标签

**已确认**：V2 taxonomy 定义 L01–L17（17 类）和对应 L2 子类。元数据记录 code 到连续整数索引映射；抽查映射为 L01→0 到 L17→16。`y_l1/y_l2` 均存整数索引，而非原始 code。通过 `field_names` 加 `dataset_id` 与候选标注表 `(dataset_id, field_name)` 关联。

当前实际计数：SUGGESTED 1158、REVIEW 491、UNLABELED 73。构图策略将前三者中的 SUGGESTED、REVIEW、CONFIRMED 放入监督 mask；UNLABELED/REJECTED 保留图节点但 `y=-1` 且 mask=false。**已确认的重要含义**：SUGGESTED 与 REVIEW 是候选标签，并不代表人工确认；它们被纳入首轮训练是临时策略，应在训练配置和评估结果中明确记录。L2 首轮不训练。

## 2. 项目 B：代码结构与实现

**已确认**：参考项目确实存在于 `machine_learning/_external_reference/GNN2/`。题目中所说的项目根目录 `_external_reference/GNN2/` 并不存在；实际参考目录是在 `machine_learning/` 内。未修改其原始代码。

- `machine_learning/zweistufig/netzwerk.py`：`Spaltenmodell` 为单行 412D 输入 MLP；`KantenSchicht` 将源节点隐状态与 6D 边特征编码为消息，以门控权重汇总到目标节点，再做残差更新与 LayerNorm；`Graphmodell` 接收 K 类初始 logits（不是原始 412D 特征），输出 `logits + correction`。
- `daten.py`：加载器要求固定 `412-6-v2` schema、特征名和边特征名完全匹配；检查数组形状、有限值、索引范围、字段索引及标签状态一致性。
- `daten_vorbereiten.py`：从 manifest 读取来源表、字段审核状态和标签，利用项目 A 的 `extract_features` 与 `extract_edge_features` 生成图，并输出带 `x/edge_index/edge_attr/y/mask` 的 NPZ 和字段映射 manifest。
- `vorverarbeitung.py`：只用监督训练节点拟合部分统计量的中心与尺度；字段名 embedding 行归一化、计数 log1p，适用统计量按 mask 处理。实现硬编码 412 维及特征列区间，紧耦合当前 schema。
- `trainieren.py`：第一阶段 MLP；按 `source_group` 做 grouped OOF，为训练图生成 out-of-fold logits；再在全部 train 数据拟合最终 MLP，为 val/test 生成 logits；图模型以监督节点计算分类交叉熵，以验证集训练见过类别上的 loss 选择 epoch。保存模型参数、预处理参数、类别字典、配置、过程指标、预测及校验信息。
- `vorhersagen.py`：校验模型包哈希、类别/特征/embedding 配置，加载两模型，输出按字段映射的 MLP 与 GNN 预测及 logits。
- `OOF_Pruefung.json` 与训练逻辑：保留各折 train/held groups、各折缺失训练类别记录；分组逻辑避免同一来源组在 OOF 拆分中泄漏。

**已确认限制**：参考项目只包含两阶段结构中的 MLP 与边感知修正 GNN，并没有可直接套用的纯 412D 输入 GNN 训练入口。项目 B 的输入 manifest/字段审核词汇为独立格式（如 `freigegeben`），而项目 A 使用 `SUGGESTED/REVIEW/UNLABELED` 等状态。

## 3. 数据兼容性

| 项目 | 结论 |
|---|---|
| 节点特征维度和顺序 | **已确认兼容定义**：项目 B 的加载器直接从项目 A 包导入 `FEATURE_NAMES`；特征提取器也是同一代码接口。不能只依据“412”判断，但其 schema 名称序列确有严格比较。训练读取项目 A 已生成的 `output_v2` 时仍需显式比对 meta 中完整名称序列与实际文件。 |
| 边特征维度和顺序 | **已确认兼容定义**：B 同样导入 A 的 `EDGE_FEATURE_NAMES` 并比较完整列表，都是上文 6 项顺序。 |
| Graph 结构 | **已确认兼容基本张量**：两者都是 `edge_index[2,E]`、`edge_attr[E,6]` 的有向边格式，构边特征实现同源。A 的 `output_v2` 是已有缓存，不应为训练重新构图。 |
| NPZ 标签字段 | **不兼容，需 adapter**：A 为 `y_l1/y_l2/label_mask/label_mask_l1/label_mask_l2`；B 要求 `y/mask`。适配时应只映射 L1，保留原状态与关联信息，不改写 A 产物。 |
| 类别定义 | **不兼容，需重新接入**：B 类别由其 manifest 动态定义，示例/Pilot 不等同 A 的 L01–L17。需使用 A 的 `l1_code_to_index` 固定 17 类映射，不读取 B 类别表。 |
| 状态政策 | **不兼容，需重新实现映射**：B 加载验证假设监督标签必须是 `freigegeben`；A 当前候选训练政策允许 SUGGESTED/REVIEW。应直接依据 A 的 L1 mask 和 status 字段，不复用其状态硬断言。 |
| 分割与 OOF | **部分可复用**：B 要求 manifest 已提供 train/validation/test 和 `source_group`。A 当前 126 图元数据未提供分割字段；需先按 Graph（数据集）分割并记录固定 seed。训练图间不能按节点随机划分，否则同一数据集字段泄漏。 |

## 4. 可复用与需适配模块

**可复用思路/模块**：边感知消息传递层、门控消息聚合、残差修正结构、logits 相加、grouped OOF 的避免泄漏原则、折审计、模型包哈希/配置快照与预测输出设计。由于两项目同属一个 Python 包且参考代码引用项目 A 特征模块，可考虑挑选性复用经适配的模型定义。

**不应原样复用**：`daten_vorbereiten.py` 会重新读来源数据并生成特征/边，和复用 A 现有缓存这一目标冲突；B 的独立 manifest、Pilot 类别表和 `freigegeben` 状态断言；B 的特定特征缩放区间若未基于 A schema 再核验，也不能作为隐式标准。项目 B 不使用 1588 维特征；报告中没有将其纳入方案。

## 5. 统一训练框架建议

共享部分应建立为只读数据适配、统一分割清单、schema/完整性校验、L1 标签映射与 mask、预处理器、训练配置、评估计算、模型包/预测导出。以项目 A `output_v2` 为唯一数据入口；adapter 产出内存对象或新的训练专用清单，不覆盖图文件。

### 模型 A：纯 GNN

**需开发**：节点编码器 `412→hidden`；基于 6D `edge_attr` 的边条件消息传递层；最终 `17` 类分类头；按 `label_mask_l1` 计算 loss。可参考 B 的 KantenSchicht 作为候选层，但需输入节点特征而非 logits，并用 17 类输出。

### 模型 B：MLP + GNN 两阶段

**可适配参考实现**：MLP 输入 412D、输出 17 logits；GNN 接 logits、`edge_index`、6D `edge_attr`，输出 17D 修正量并与初始 logits 残差相加。OOF 仅对 train 图生成第二阶段训练输入；validation/test 的第一阶段预测来自仅用 train 拟合的 MLP。

两模型共享完全相同的图级 train/validation/test 清单、标签 mask 与指标。建议报告 Accuracy、按真实样本出现类别计算的 Macro-F1、每类 Recall、混淆矩阵及 Cross-Entropy；同时注明类别覆盖、忽略节点数、SUGGESTED/REVIEW 各自计数。验证集只用于选择/早停；测试集只用于最终评估。

## 6. 问题与人工确认事项

1. **已确认**：指定根目录下的 `_external_reference/GNN2/` 路径不存在；实际参考副本在 `machine_learning/_external_reference/GNN2/`。后续开发是否以这个副本为参考，当前报告按是处理。
2. **待确认**：126 个数据集如何划分，是否要按数据源/地区/数据集族分组，避免高度相似数据集跨集合泄漏。划分粒度必须是 Graph，不能字段级随机划分。
3. **待确认**：SUGGESTED 与 REVIEW 是否都进入主训练结果，或应分别训练/报告敏感性对比。现有构图产物将两者均设 mask=true。
4. **待确认**：若某些 L1 类别在 train 中缺失，是否仍固定输出 17 logits 并报告未见类别，还是先调整划分以尽量覆盖；不得重编号为 Pilot 类别。
5. **待确认**：选择模型的主要指标及损失、类别不平衡处理与随机种子策略。
6. **已确认风险**：完全连接会让每个节点聚合所有其他字段，图内传播可能平滑预测；GNN 的评价重点应是独立数据集泛化，且与同一划分上的 MLP 基线对照。
7. **已确认风险**：B OOF 对按 source_group 分组的表格来源设计。对 A 需要重新定义 group（至少 dataset_id/图级，必要时更高层来源组），并校验折内稀有类别覆盖；原 `source_group` 契约不能照搬。

## 7. 推荐开发顺序

1. 锁定图级 split 清单及分组规则，统计每个 split 的标签状态和 L1 覆盖。
2. 实现只读 A 数据 adapter 与 schema/标签完整性校验；以 taxonomy code 绑定 17 类映射。
3. 定义统一评估、预处理和模型包接口，先保证两模型使用同一份分割及指标口径。
4. 开发纯 GNN 并完成小规模功能核验，再按固定 split 训练评估。
5. 适配 MLP 第一阶段及 grouped OOF，输出 OOF 审计；随后训练 logits 修正 GNN。
6. 对比纯 GNN、MLP 初始结果及 MLP+GNN 的 validation/test 指标，检查按类别与状态分层的误差。
7. 固化预测接口、模型包 schema、特征顺序、L1 映射、split 和数据哈希。

## 检查依据

- 项目 A：`machine_learning/graph_assembly/assemble_graphs_v2.py`、`machine_learning/graph_assembly/output_v2/graph_metadata.json`、`machine_learning/graph_assembly/output_v2/samples/*.npz`、`machine_learning/feature_extraction/config.py`、`machine_learning/feature_extraction/feature_extraction.py`、`machine_learning/edge_features/edge_extraction.py`、`machine_learning/semantic_annotation/v2/taxonomy.json`、`machine_learning/工作流程使用说明.md`。
- 项目 B：`machine_learning/_external_reference/GNN2/machine_learning/zweistufig/{netzwerk.py,daten.py,daten_vorbereiten.py,vorverarbeitung.py,trainieren.py,vorhersagen.py}`。

