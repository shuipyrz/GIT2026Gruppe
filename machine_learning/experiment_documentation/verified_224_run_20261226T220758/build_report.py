"""Export existing experiment records; does not load or train models."""
import csv
import json
import shutil
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
ML = ROOT / 'machine_learning'
RUN = ML / 'models/verified_224_runs/run_20261226T220758_450382Z'
OUT = Path(__file__).resolve().parent
MODELS = ('pure_mlp', 'pure_gnn', 'staged_correction', 'joint')
CODES = list(json.loads((RUN / 'label_mapping.json').read_text(encoding='utf-8'))['l1_code_to_index'])


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, records):
    keys = list(dict.fromkeys(k for r in records for k in r))
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(records)


def macro(records, key):
    return mean(float(r[key]) for r in records) if records else None


def main():
    names = {c['code']: c['name_zh'] for c in read(ML / 'semantic_annotation/v2/taxonomy.json')['l1_categories']}
    metrics, per_class, matrices, history = [], [], [], []
    for model in MODELS:
        folder = RUN / model
        for split in ('validation', 'test'):
            m = read(folder / f'{split}_metrics.json'); pc = m['per_class']
            assert [r['class_id'] for r in pc] == CODES
            cm = m['confusion_matrix']; assert sum(map(sum, cm)) == m['supervised_nodes']
            assert [sum(r) for r in cm] == [r['support'] for r in pc]
            metrics.append(dict(model=model, split=split, loss=m['loss'], accuracy=m['accuracy'],
                                macro_precision=macro(pc, 'precision'), macro_recall=macro(pc, 'recall'),
                                macro_f1=m['macro_f1'], weighted_f1=m['weighted_f1'], supervised_nodes=m['supervised_nodes']))
            if split == 'test':
                per_class.extend(dict(model=model, class_name=names[r['class_id']], **r) for r in pc)
                shutil.copyfile(folder / 'test_confusion_matrix.csv', OUT / f'{model}_test_confusion.csv')
            matrices.extend(dict(model=model, split=split, true_class=a, predicted_class=b, count=cm[i][j])
                            for i, a in enumerate(CODES) for j, b in enumerate(CODES))
    for stage in (*MODELS, 'staged_final_mlp', 'oof/fold_0', 'oof/fold_1', 'oof/fold_2'):
        for r in rows(RUN / stage / 'training_history.csv'):
            history.append(dict(stage=stage, **r))
    write('metrics_all.csv', metrics); write('test_per_class.csv', per_class)
    write('confusion_matrices_long.csv', matrices); write('training_history_all.csv', history)
    split_rows = rows(ML / 'graph_split_analysis/verified_224/graph_split_manifest.csv')
    split_by_id = {r['dataset_id']: r['split'] for r in split_rows}
    graph_rows = rows(ML / 'graph_assembly/output_verified_224/graph_manifest.csv')
    counts = []
    for split in ('train', 'validation', 'test'):
        gs = [r for r in graph_rows if split_by_id[r['dataset_id']] == split]
        counts.append(dict(split=split, graphs=len(gs), **{k:sum(int(r[k]) for r in gs)
                       for k in ('node_count','edge_count','supervised','unsupervised')}))
    write('split_counts.csv', counts)
    stats = read(ML / 'graph_split_analysis/verified_224/split_summary.json')['splits']
    write('split_class_distribution.csv', [dict(split=s['split'], class_id=c, class_name=names[c],
          nodes=s[f'{c}_nodes'], graphs=s[f'{c}_graphs']) for s in stats for c in CODES])
    old_dirs = [ML / 'models/mlp_final_runs/run_20261215T222744_636187Z',
                ML / 'models/training_runs/run_20261215T231306_202986Z',
                ML / 'models/gnn_correction_runs/run_20261215T234745_232117Z',
                ML / 'models/mlp_gnn_joint_runs/run_20261216T111158_456056Z']
    comparison = []
    for model, folder in zip(MODELS, old_dirs):
        f = 'test_metrics_complete.json' if model == 'pure_gnn' else 'test_summary.json'
        old = read(folder / f); new = read(RUN / model / 'test_metrics.json')
        for period, obj, n in [('old_126', old, 17), ('new_224', new, 16)]:
            pc = obj.get('per_class', obj.get('per_class_metrics', []))
            comparison.append(dict(model=model, run=folder.name if n == 17 else RUN.name, period=period,
                class_space=n, loss=obj.get('loss', obj.get('test_loss')), accuracy=obj['accuracy'],
                macro_precision=macro(pc, 'precision'), macro_recall=macro(pc, 'recall'),
                macro_f1=obj['macro_f1'], weighted_f1=obj['weighted_f1']))
    write('old_new_test_comparison.csv', comparison)
    old_history = []
    for model, folder in zip(MODELS, old_dirs):
        epochs = (rows(folder / 'epoch_history.csv') if model == 'pure_gnn'
                  else read(folder / 'training_history.json')['epochs'])
        old_history.extend(dict(model=model, run=folder.name, **r) for r in epochs)
    write('old_training_history.csv', old_history)
    old_history = []
    for model, folder in zip(MODELS, old_dirs):
        epochs = (rows(folder / 'epoch_history.csv') if model == 'pure_gnn'
                  else read(folder / 'training_history.json')['epochs'])
        old_history.extend(dict(model=model, run=folder.name, **r) for r in epochs)
    write('old_training_history.csv', old_history)
    lines = ['# GeoDienst 224 Graph 四模型实验记录', '', f'主运行 ` {RUN.name} `。仅整理已有记录，未训练或重新评价模型。', '',
        '## 数据与划分', '', '224 张完全连接 Graph，2,946 节点，2,254 监督、692 非监督。节点 412 维，边 6 维。按有向边条目计数。', '',
        '| 集合 | Graph | 节点 | 边 | 监督 | 非监督 |', '|---|---:|---:|---:|---:|---:|']
    lines += [f"| {r['split']} | {r['graphs']} | {r['node_count']} | {r['edge_count']} | {r['supervised']} | {r['unsupervised']} |" for r in counts]
    lines += ['', '132 个 group，其中 110 个单例、22 个多 Graph 组。固定种子 20261215，跨集合 group 数为 0。训练覆盖 16 类；L14 保留在 taxonomy，内部索引排除。分组证据包括既有分组、内容哈希、特定产品名称、发布机构和字段结构等。识别并不能保证发现所有潜在关联。', '',
        '| 类别 | Training | Validation | Test |', '|---|---:|---:|---:|']
    for c in CODES:
        ns = [s[f'{c}_nodes'] for s in stats]
        lines.append(f"| {c} {names[c]} | {ns[0]} | {ns[1]} | {ns[2]} |")
    lines += ['| L14 遥感与派生产品 | 0 | 0 | 0 |', '',
        '节点预处理对名称向量逐行 L2 归一化，对计数先 log1p，连续变量按训练节点拟合均值与标准差，条件统计仅在适用时拟合和标准化，类型与适用位保持不变。OOF 各折单独用该折拟合部分估计参数。', '',
        '节点特征包括 384 维名称向量、5 维类型、3 维缺失率/唯一率/值数量、7 维数值统计、3 维文本统计及 10 维适用性标记。6 维边特征为语义相似度、Pearson 相关、相关有效性和三种数值/文本类型组合。完全连接边双向保存，无自环。', '',
        'OOF 在训练集上按 group 分三折，每折 104 张拟合、52 张留出。三折拟合部分均覆盖 16 类，跨折 group 为 0。用留出预测训练 Correction，验证与测试使用全训练集 Final MLP 的 logits。折内 MLP 早停使用固定 Validation。', '',
        '## 训练设置', '', '统一 CPU、Adam、学习率 0.001、无类别权重的交叉熵，仅监督节点计入损失。MLP 使用全批监督节点；图模型逐图累积按监督节点数归一化的梯度，每轮一次更新。', '',
        '| 模型 | 最大轮数 | 实际轮数 | 最佳轮 | 选择标准 |', '|---|---:|---:|---:|---|']
    for model, maxep in zip(MODELS, (400,200,200,100)):
        c = read(RUN/model/'complete.json')
        lines.append(f"| {model} | {maxep} | {c['epochs_run']} | {c['best_epoch']} | {c['selection']} |")
    lines += ['', 'MLP 为 412→64→16 的 ReLU 网络，耐心值 30。Pure GNN 将节点特征投影至 64 维，使用两层边条件门控消息传递。分阶段模型固定 MLP logits，由 GNN 学习残差；Joint 同时更新 MLP 与残差网络。其余三种图模型记录未启用早停。', '',
        '## 当前评价结果', '', '| 模型 | 集合 | Loss | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in metrics:
        lines.append(f"| {r['model']} | {r['split']} | {r['loss']:.4f} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} |")
    lines += ['', 'Macro P/R 为现有逐类结果的 16 类等权平均，零分母按原实现记 0。混淆矩阵行是真实类，列是预测类。Pure GNN 在本次 Test 的 Accuracy、Macro F1 和 Weighted F1 最高。', '',
        '## 旧实验 Test 对比', '', '| 模型 | 版本 | Loss | Accuracy | Macro F1 | Weighted F1 |', '|---|---|---:|---:|---:|---:|']
    for r in comparison:
        lines.append(f"| {r['model']} | {r['period']} | {r['loss']:.4f} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} |")
    lines += ['', '旧运行分别为 MLP `run_20261215T222744_636187Z`、GNN `run_20261215T231306_202986Z`、Correction `run_20261215T234745_232117Z`、Joint `run_20261216T111158_456056Z`。采用各自保存的 Test 指标。旧版 126 图、17 类输出与旧标签和划分；新版 224 图、两阶段自动标注及 L1 一致性筛选、16 类输出和统一分组划分。测试节点与类别空间不同，变化不能归因于单一因素。旧版部分评估未保存 Macro P/R，见对比 CSV 中可用的 Test 逐类结果。', '',
        '## 运行与解释限制', '', '首轮运行已在选定 checkpoint 后评价 Test。随后依据 Training 标签修复 OOF 类别覆盖，重训 OOF 和 Correction。当前运行复用首轮 Pure MLP、Pure GNN、Joint 的未变阶段，未复制 Test 指标。记录称分组调整未使用 Test 指标。Test 已被重复评价，后续使用时应考虑这一事实。', '',
        'L14 无监督样本。类别不均衡，Test 中部分类别仅 1–3 个节点；单次划分的指标存在较大不确定性。标签由自动标注与部分 L1 一致性筛选产生，不能视为人工金标准。', '',
        '## 文件与来源', '', '`metrics_all.csv` 包含全部指标；`test_per_class.csv` 包含逐类结果；`confusion_matrices_long.csv` 包含两集合混淆矩阵，另有四个 Test 宽表；`training_history_all.csv` 包含四模型、Final MLP 和三折 OOF 的已有历史。`old_new_test_comparison.csv` 保存旧新版 Test 指标。', '',
        '原始来源位于 `machine_learning/models/verified_224_runs/run_20261226T220758_450382Z/` 的配置、历史、指标与 OOF 文件，`machine_learning/models/train_verified_224.py`、`mlp_preprocessing.py`、`mlp_gnn.py`、`pure_gnn.py`，以及 `machine_learning/graph_split_analysis/verified_224/` 和 `machine_learning/graph_assembly/output_verified_224/`。旧运行目录名见上。', '']
    lines = [line.replace('旧版部分评估未保存 Macro P/R，见对比 CSV 中可用的 Test 逐类结果。',
                          '旧版 Macro P/R 从保存的逐类 Test 指标等权计算。') for line in lines]
    lines += ['## 补充划分与特征说明', '',
              '旧版划分 88/19/19 图，监督节点 1158/261/230。旧 MLP、GNN、Correction、Joint 最佳轮分别为 247、83、6、87。旧版四种模型也使用 Adam 和 0.001 学习率。', '',
              '分组证据包括既有分组、内容哈希、特定产品名称、发布机构和字段结构等。识别并不能保证发现所有潜在关联。', '',
              '节点特征包括 384 维名称向量、5 维类型、3 维缺失率/唯一率/值数量、7 维数值统计、3 维文本统计及 10 维适用性标记。6 维边特征为语义相似度、Pearson 相关、相关有效性和三种数值/文本类型组合。完全连接边双向保存，无自环。', '',
              '详细旧运行历史见 `old_training_history.csv`。各历史文件空白单元格表示原日志未记录该指标。', '']
    (OUT / 'report.md').write_text('\n'.join(lines), encoding='utf-8')
    print('Exported', len(metrics), 'metric rows,', len(per_class), 'class rows,', len(matrices), 'matrix cells,', len(history), 'history rows')


if __name__ == '__main__':
    main()
