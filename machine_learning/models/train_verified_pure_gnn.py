"""Train only Pure GNN on the fixed verified-224 split."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from machine_learning.models import train_verified_224 as v


def run(run_dir: Path, *, kind: str = 'pure_gnn'):
    if kind not in ('pure_gnn', 'gnn_mlp'):
        raise ValueError(f'Unsupported model: {kind}')
    torch.set_num_threads(1)
    v.pure.set_seed(v.SEED)
    manifest = v.SPLIT_DIR / 'graph_split_manifest.csv'
    groups = v.SPLIT_DIR / 'graph_groups.csv'
    metadata = v.GRAPH_DIR / 'graph_metadata.json'
    data = v.load_graph_dataset(v.GRAPH_DIR, manifest, metadata)
    if data.l1_code_to_index != {c: i for i, c in enumerate(v.CODES)}:
        raise ValueError('Unexpected label mapping')
    splits = {s: data.get_split(s) for s in ('train', 'validation', 'test')}
    if [len(g) for g in splits.values()] != [156, 34, 34]:
        raise ValueError('Unexpected fixed split')
    group_rows = {r['dataset_id']: r for r in v.read_csv(groups)}
    group_splits = {}
    for r in v.read_csv(manifest):
        g = group_rows[r['dataset_id']]
        if (g['group_id'], g['split']) != (r['group_id'], r['split']):
            raise ValueError('Group mapping mismatch')
        group_splits.setdefault(r['group_id'], set()).add(r['split'])
    if len(group_rows) != 224 or any(len(s) != 1 for s in group_splits.values()):
        raise ValueError('Group split leakage or incomplete groups')
    config = {'model': kind, 'seed': v.SEED, 'model_config': v.GNN_CFG,
              'manifest_sha256': v.sha(manifest), 'groups_sha256': v.sha(groups),
              'metadata_sha256': v.sha(metadata), 'runner_sha256': v.sha(Path(__file__)),
              'training_module_sha256': v.sha(Path(v.__file__))}
    config_path = run_dir / 'run_config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Run input changed; choose a new output directory')
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError('Output directory is not empty; choose a new directory')
    else:
        v.write_json(config_path, config)
    v.write_json(run_dir / 'label_mapping.json', {'l1_code_to_index': data.l1_code_to_index,
                                                'excluded': ['L14']})
    params = v.fit_parameters([g.x for g in splits['train']])
    v.save_parameters(params, run_dir / 'preprocessing.json')
    train = v.processed(splits['train'], params)
    val = v.processed(splits['validation'], params)
    folder = run_dir / kind
    model, _ = v.train_graph_model(folder, kind, train, val)
    summary = []
    for split, graphs in (('validation', val), ('test', v.processed(splits['test'], params))):
        m = v.metrics(model, graphs, v.gnn_forward, detailed=True)
        v.write_json(folder / f'{split}_metrics.json', m)
        v.write_csv(folder / f'{split}_per_class.csv', m['per_class'])
        v.write_csv(folder / f'{split}_confusion_matrix.csv', [
            {'true_class': v.CODES[i], **{c: row[j] for j, c in enumerate(v.CODES)}}
            for i, row in enumerate(m['confusion_matrix'])])
        summary.append({'model': kind, 'split': split,
                        **{k: m[k] for k in ('loss', 'accuracy', 'macro_f1', 'weighted_f1', 'supervised_nodes')}})
    v.write_csv(run_dir / 'metrics_summary.csv', summary)
    v.write_json(run_dir / 'finished.json', {'models': [kind], 'test_used_for_selection': False})
    print('Training complete:', run_dir, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, help='New output directory, or matching interrupted run')
    args = parser.parse_args()
    destination = args.run_dir or v.RUNS / datetime.now(timezone.utc).strftime('pure_gnn_%Y%m%dT%H%M%S_%fZ')
    run(destination)
