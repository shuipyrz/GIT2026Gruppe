# 跨系列泛化正式数据划分分析

## 划分概况

固定随机种子：`20261215`。七个系列均作为完整单位分配；四个 DUP 完全重复组已嵌套在 WRRL/Hochwasserrisikokarte 系列中，按系列只计一次。

| 集合 | Graph 数 | 比例 | 监督节点 | SUGGESTED | REVIEW |
|---|---:|---:|---:|---:|---:|
| train | 88 | 69.8% | 1158 | 825 | 333 |
| validation | 19 | 15.1% | 261 | 181 | 80 |
| test | 19 | 15.1% | 230 | 152 | 78 |

正式划分为 Train/Validation/Test = 88/19/19。七个数据系列均作为完整单位分配，没有为了满足比例拆分系列。

## 七个系列的分配

| series_group_id | 数据系列 | Graph 数 | split |
|---|---|---:|---|
| SER_HWPV | Hochwasservorsorge Dresden | 2 | validation |
| SER_HWRK | Hochwasserrisikokarte | 6 | train |
| SER_INFO_BF | Infoportal Barrierefreiheit | 8 | train |
| SER_INSPIRE_SN | INSPIRE SN | 7 | test |
| SER_KALT | Kaltluftvolumenstrom | 3 | test |
| SER_KUEK5 | Dresden KUEK5 | 14 | train |
| SER_WRRL | WRRL | 7 | train |

## L1 类别分布

每格为“监督节点数 / 涉及 Graph 数”。

| 类别 | train | validation | test |
|---|---:|---:|---:|
| L01 | 91 / 38 | 21 / 7 | 16 / 9 |
| L02 | 156 / 56 | 38 / 12 | 29 / 9 |
| L03 | 2 / 1 | 0 / 0 | 1 / 1 |
| L04 | 8 / 4 | 1 / 1 | 0 / 0 |
| L05 | 12 / 5 | 1 / 1 | 3 / 1 |
| L06 | 6 / 6 | 1 / 1 | 0 / 0 |
| L07 | 0 / 0 | 0 / 0 | 0 / 0 |
| L08 | 34 / 6 | 4 / 2 | 7 / 1 |
| L09 | 67 / 28 | 13 / 6 | 17 / 4 |
| L10 | 22 / 2 | 12 / 1 | 2 / 1 |
| L11 | 37 / 12 | 14 / 1 | 4 / 3 |
| L12 | 8 / 4 | 2 / 1 | 4 / 3 |
| L13 | 53 / 11 | 8 / 3 | 12 / 3 |
| L14 | 0 / 0 | 0 / 0 | 0 / 0 |
| L15 | 529 / 88 | 114 / 19 | 104 / 19 |
| L16 | 17 / 13 | 4 / 3 | 4 / 4 |
| L17 | 116 / 80 | 28 / 14 | 27 / 19 |

Train 覆盖全部当前有样本的类别；L07/L14 在现有统计中为 0。Validation 和 Test 的覆盖以系列完整性为前提，不能为了覆盖稀有类拆系列。

## 完整分组与跨系列测试

- 126 个 dataset_id 全部且仅出现一次：通过。
- 七个系列各自只出现在一个 split：通过。
- 四个 SHA-256 DUP 组各自只出现在一个 split：通过；未跨集合。
- 其余独立 Graph 作为单独单位分配。
- Validation 至少包含一个 Train 未见系列：是。
- Test 至少包含一个 Train 未见系列：是。
- Validation 与 Test 的系列互不重复：是。
- 本方案采用跨数据系列泛化设置：Validation 和 Test 均包含 Train 未见过的完整系列。

## 划分可行性说明

七系列的 Graph 数为 SER_HWPV=2, SER_HWRK=6, SER_INFO_BF=8, SER_INSPIRE_SN=7, SER_KALT=3, SER_KUEK5=14, SER_WRRL=7，系列总计 47 个 Graph，余下 79 个独立 Graph。划分时枚举了 4 系列 Train、1 系列 Validation、2 系列 Test 的组合；剩余独立 Graph 按目标容量分配，并以固定种子进行类别平衡搜索。系列分配依据标签分布和规模评分确定。

本次实际达到 88/19/19，同时保持所有系列完整。Train 覆盖全部当前有样本的 L1 类别；稀有类别在 Validation/Test 的覆盖受完整系列约束，详见类别表。

## 标签与文件约束

- 继续使用项目 A 原始 L01–L17 映射，不重编号。
- 划分依据为现有 Graph、`graph_statistics.csv` 和 `graph_groups.csv`；未修改源 NPZ 内容。
- 未修改 NPZ、节点特征、边特征和标签；未训练模型。
- 正式文件位于 `machine_learning/graph_split_analysis/`。

## 结果文件

- `machine_learning/graph_split_analysis/graph_split_manifest.csv`：正式逐 Graph split 归属。
- `machine_learning/graph_split_analysis/split_statistics.csv`：正式集合规模、状态数、类别节点数与覆盖 Graph 数。
- `machine_learning/graph_split_analysis/split_analysis.md`：正式分配、类别覆盖和完整性分析。
