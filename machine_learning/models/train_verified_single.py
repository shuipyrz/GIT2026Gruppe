"""Train one of the four existing models on the fixed verified-224 split."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from machine_learning.models import train_verified_224 as v

MODELS = ('pure_mlp', 'pure_gnn', 'staged_correction', 'joint')


def load_inputs():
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
    rows = v.read_csv(manifest)
    group_splits = {}
    for r in rows:
        g = group_rows[r['dataset_id']]
        if (g['group_id'], g['split']) != (r['group_id'], r['split']):
            raise ValueError('Group mapping mismatch')
        group_splits.setdefault(r['group_id'], set()).add(r['split'])
    if len(group_rows) != 224 or any(len(s) != 1 for s in group_splits.values()):
        raise ValueError('Group split leakage or incomplete groups')
    return data, splits, rows, (manifest, groups, metadata)


def train_staged(run_dir, train_raw, val_raw, rows, params):
    train_rows = [{**r, 'effective_group_key': r['group_id']} for r in rows if r['split'] == 'train']
    folds, repair = v.ensure_fold_coverage(v.oof._make_fold_manifest(train_rows), train_raw)
    fold_by_id = {r['dataset_id']: int(r['fold_id']) for r in folds}
    group_folds = {}
    for r in folds:
        group_folds.setdefault(r['group_id'], set()).add(r['fold_id'])
    if len(fold_by_id) != 156 or any(len(s) != 1 for s in group_folds.values()):
        raise ValueError('OOF group leakage')
    v.write_csv(run_dir / 'oof/fold_manifest.csv', folds)
    reports, index = [], {}
    logits_dir = run_dir / 'oof/logits'
    logits_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(3):
        fit = [g for g in train_raw if fold_by_id[g.dataset_id] != fold]
        held = [g for g in train_raw if fold_by_id[g.dataset_id] == fold]
        counts = torch.zeros(v.NCLASS, dtype=torch.long)
        for g in fit:
            counts += torch.bincount(g.y_l1[g.label_mask_l1], minlength=v.NCLASS)
        missing = [c for i, c in enumerate(v.CODES) if counts[i] == 0]
        fp = v.fit_parameters([g.x for g in fit])
        folder = run_dir / 'oof' / f'fold_{fold}'
        print(f'Training OOF fold {fold}', flush=True)
        model, _ = v.train_mlp(folder, fit, val_raw, fp)
        saved = v.save_logits(folder / 'held_logits', held, model, fp, 'train', fold_by_id)
        for did, filename in saved.items():
            index[did] = f'../fold_{fold}/held_logits/{filename}'
        reports.append({'fold_id': fold, 'fit_graphs': len(fit), 'held_graphs': len(held),
                        'fit_missing_classes': missing, 'preprocessing_fit_nodes': fp['fit_row_count']})
    v.write_json(logits_dir / 'index.json', index)
    v.write_json(run_dir / 'oof/fold_validation.json',
                 {'cross_fold_group_count': 0, 'coverage_repair': repair, 'folds': reports})
    train_corr = v.load_logits(train_raw, logits_dir, 'train', fold_by_id)
    final_mlp, _ = v.train_mlp(run_dir / 'staged_final_mlp', train_raw, val_raw, params)
    val_dir = run_dir / 'staged_logits/validation'
    v.save_logits(val_dir, val_raw, final_mlp, params, 'validation')
    val_corr = v.load_logits(val_raw, val_dir, 'validation')
    model, _ = v.train_graph_model(run_dir / 'staged_correction', 'correction', train_corr, val_corr)
    return model, val_corr, final_mlp


def run(model_name, run_dir, check_only=False):
    torch.set_num_threads(1)
    v.pure.set_seed(v.SEED)
    _, splits, rows, paths = load_inputs()
    if check_only:
        print(f'Input check passed for {model_name}: 156 train, 34 validation, 34 test; no training')
        return
    config = {'model': model_name, 'seed': v.SEED, 'mlp': v.MLP_CFG, 'gnn': v.GNN_CFG,
              'correction': v.CORR_CFG, 'input_hashes': {p.name: v.sha(p) for p in paths},
              'runner_sha256': v.sha(Path(__file__)), 'training_module_sha256': v.sha(Path(v.__file__))}
    config_path = run_dir / 'run_config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != config:
            raise ValueError('Run input changed; choose a new output directory')
        if (run_dir / 'finished.json').exists():
            raise ValueError('Run already complete; choose a new output directory')
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError('Output directory is not empty; choose a new directory')
    else:
        v.write_json(config_path, config)
    v.write_json(run_dir / 'label_mapping.json', {'l1_code_to_index': {c: i for i, c in enumerate(v.CODES)},
                                                'excluded': ['L14']})
    train_raw, val_raw = splits['train'], splits['validation']
    params = v.fit_parameters([g.x for g in train_raw])
    v.save_parameters(params, run_dir / 'preprocessing.json')
    final_mlp = None
    if model_name == 'pure_mlp':
        model, _ = v.train_mlp(run_dir / model_name, train_raw, val_raw, params)
        val, forward = v.processed(val_raw, params), v.mlp_forward
    elif model_name in ('pure_gnn', 'joint'):
        train, val = v.processed(train_raw, params), v.processed(val_raw, params)
        model, _ = v.train_graph_model(run_dir / model_name, model_name, train, val)
        forward = v.gnn_forward
    elif model_name == 'staged_correction':
        model, val, final_mlp = train_staged(run_dir, train_raw, val_raw, rows, params)
        forward = v.correction_forward
    else:
        raise ValueError('Unknown model')
    if model_name == 'staged_correction':
        test_dir = run_dir / 'staged_logits/test'
        v.save_logits(test_dir, splits['test'], final_mlp, params, 'test')
        test = v.load_logits(splits['test'], test_dir, 'test')
    else:
        test = v.processed(splits['test'], params)
    summary = []
    folder = run_dir / model_name
    for split, graphs in (('validation', val), ('test', test)):
        m = v.metrics(model, graphs, forward, detailed=True)
        v.write_json(folder / f'{split}_metrics.json', m)
        v.write_csv(folder / f'{split}_per_class.csv', m['per_class'])
        v.write_csv(folder / f'{split}_confusion_matrix.csv', [
            {'true_class': v.CODES[i], **{c: row[j] for j, c in enumerate(v.CODES)}}
            for i, row in enumerate(m['confusion_matrix'])])
        summary.append({'model': model_name, 'split': split,
                        **{k: m[k] for k in ('loss', 'accuracy', 'macro_f1', 'weighted_f1', 'supervised_nodes')}})
    v.write_csv(run_dir / 'metrics_summary.csv', summary)
    v.write_json(run_dir / 'finished.json', {'models': [model_name], 'test_used_for_selection': False})
    print('Training complete:', run_dir, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--run-dir', type=Path, help='New directory or matching interrupted run')
    parser.add_argument('--check-only', action='store_true', help='Validate inputs without training or writing outputs')
    args = parser.parse_args()
    destination = args.run_dir or v.RUNS / datetime.now(timezone.utc).strftime(args.model + '_%Y%m%dT%H%M%S_%fZ')
    run(args.model, destination, args.check_only)
