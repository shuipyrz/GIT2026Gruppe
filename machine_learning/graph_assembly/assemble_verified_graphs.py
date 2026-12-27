"""Build 224 graphs from final verified supervision, retaining all field nodes."""
from __future__ import annotations

import csv
import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from machine_learning.dataset_discovery.manifest import PROJECT_DIR
from machine_learning.edge_features import EDGE_FEATURE_NAMES, extract_edge_features
from machine_learning.feature_extraction import FEATURE_NAMES, extract_features
from machine_learning.feature_extraction.config import EMBEDDING_MODEL
from machine_learning.graph_assembly.assemble_graphs_v2 import _atomic_json, _atomic_npz, _sha256, _safe_id
from machine_learning.semantic_annotation.v2.annotate_fields import load_taxonomy

ROOT = PROJECT_DIR
VERIFIED = ROOT / 'machine_learning/semantic_annotation/v2/verified_pro_review'
OLD_MANIFEST = ROOT / 'machine_learning/dataset_filtering/output/revised/selected_data/selected_dataset_manifest.csv'
NEW_MANIFEST = ROOT / 'machine_learning/dataset_discovery/output/targeted_collection_v1/selected_dataset_manifest.csv'
CACHED = ROOT / 'machine_learning/graph_assembly/output_v2'
OUT = ROOT / 'machine_learning/graph_assembly/output_verified_224'
L1_CODES = tuple(f'L{i:02d}' for i in range(1, 18) if i != 14)
L1_INDEX = {code: i for i, code in enumerate(L1_CODES)}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    l1, _, _ = load_taxonomy()
    annotations = read_csv(VERIFIED / 'verified_semantic_annotations.csv')
    by_dataset = defaultdict(dict)
    for row in annotations:
        did, name = row['dataset_id'], row['field_name']
        if name in by_dataset[did] or row['supervision_enabled'] not in ('True', 'False'):
            raise ValueError(f'Invalid or duplicate annotation: {did}/{name}')
        enabled = row['supervision_enabled'] == 'True'
        if (enabled and row['l1_code'] not in L1_INDEX) or (not enabled and row['l1_code']):
            raise ValueError(f'Invalid final supervision: {did}/{name}')
        by_dataset[did][name] = row
    entries = [(origin, row) for origin, path in (('original', OLD_MANIFEST), ('new', NEW_MANIFEST))
               for row in read_csv(path) if row['validation_status'] == 'Success']
    ids = [row['dataset_id'] for _, row in entries]
    if len(ids) != 224 or len(set(ids)) != 224 or set(ids) != set(by_dataset):
        raise ValueError('Dataset manifest and verified annotations do not match')
    if len({_safe_id(did) for did in ids}) != len(ids):
        raise ValueError('Dataset IDs collide after filename sanitization')
    if len(annotations) != 2946 or sum(r['supervision_enabled'] == 'True' for r in annotations) != 2254:
        raise ValueError('Unexpected verified field or supervision count')
    expected = {r['l1_code']: (int(r['fields']), int(r['datasets']))
                for r in read_csv(VERIFIED / 'class_distribution.csv')}
    cached = read_json(CACHED / 'graph_metadata.json')['graphs']
    source_hash = _sha256(VERIFIED / 'verified_semantic_annotations.csv')
    if (OUT / 'graph_metadata.json').exists():
        prior = read_json(OUT / 'graph_metadata.json')
        if prior.get('annotation_sha256') != source_hash:
            raise ValueError('Output belongs to a different annotation file; choose a new directory')
    (OUT / 'samples').mkdir(parents=True, exist_ok=True)
    model = None
    graphs, report, counts, coverage = {}, [], Counter(), defaultdict(set)
    for number, (origin, entry) in enumerate(entries, 1):
        did = entry['dataset_id']
        path = ROOT / entry['file_path'].replace('\\', '/')
        with path.open(encoding='utf-8-sig', newline='') as f:
            names = next(csv.reader(f))
        if len(set(names)) != len(names) or set(names) != set(by_dataset[did]):
            raise ValueError(f'CSV/annotation field mismatch: {did}')
        digest = _sha256(path)
        for name in names:
            if by_dataset[did][name]['source_hash'] != digest:
                raise ValueError(f'Source CSV changed since annotation: {did}')
        if origin == 'original':
            meta = cached[did]
            if meta['field_names'] != names or meta['feature_names'] != list(FEATURE_NAMES) or meta['source_csv_sha256'] != digest:
                raise ValueError(f'Cached graph source/schema mismatch: {did}')
            with np.load(CACHED / meta['sample_file'], allow_pickle=False) as z:
                x, edges, attrs = (z[k].copy() for k in ('x', 'edge_index', 'edge_attr'))
            types = meta['field_types']
        else:
            if model is None:
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
            x, actual_names, _, types = extract_features(path, model=model)
            if actual_names != names:
                raise ValueError(f'Feature field order mismatch: {did}')
            edges, attrs = extract_edge_features(path, x, field_names=names, field_types=types)
        n = len(names)
        if x.shape != (n, 412) or edges.shape != (2, n*(n-1)) or attrs.shape != (n*(n-1), 6):
            raise ValueError(f'Graph shape mismatch: {did}')
        if not np.isfinite(x).all() or not np.isfinite(attrs).all():
            raise ValueError(f'Non-finite graph features: {did}')
        enabled = np.array([by_dataset[did][name]['supervision_enabled'] == 'True' for name in names], dtype=np.bool_)
        y = np.array([L1_INDEX[by_dataset[did][name]['l1_code']] if enabled[i] else -1
                      for i, name in enumerate(names)], dtype=np.int64)
        for name, flag in zip(names, enabled):
            if flag:
                code = by_dataset[did][name]['l1_code']; counts[code] += 1; coverage[code].add(did)
        rel = f'samples/{_safe_id(did)}.npz'
        _atomic_npz(OUT / rel, {'x': x.astype(np.float32, copy=False), 'edge_index': edges.astype(np.int64, copy=False),
                    'edge_attr': attrs.astype(np.float32, copy=False), 'y_l1': y, 'label_mask_l1': enabled,
                    'label_mask': enabled.copy(), 'supervision_enabled': enabled.copy(),
                    'review_status': np.array([by_dataset[did][name]['review_status'] for name in names], dtype='U16')})
        graphs[did] = {'dataset_name': entry['dataset_name'], 'origin': origin, 'field_names': names,
                       'node_ids': [by_dataset[did][name]['node_id'] for name in names],
                       'feature_names': list(FEATURE_NAMES), 'field_types': types, 'sample_file': rel,
                       'node_count': n, 'edge_count': int(edges.shape[1]), 'node_feature_dimension': 412,
                       'edge_feature_dimension': 6, 'usable_label_count': int(enabled.sum()),
                       'masked_label_count': int((~enabled).sum()), 'source_csv_sha256': digest}
        report.append({'dataset_id': did, 'dataset_name': entry['dataset_name'], 'origin': origin,
                       'node_count': n, 'edge_count': int(edges.shape[1]), 'supervised': int(enabled.sum()),
                       'unsupervised': int((~enabled).sum()), 'sample_file': rel})
        if number % 25 == 0:
            print(f'Graphs {number}/{len(entries)}', flush=True)
    for code in l1:
        if (counts[code], len(coverage[code])) != expected[code]:
            raise ValueError(f'Final class distribution mismatch: {code}')
    maps = {'l1_code_to_index': L1_INDEX, 'l1_index_to_code': {i: c for c, i in L1_INDEX.items()},
            'l1_code_to_name': {c: l1[c]['name'] for c in L1_CODES}, 'excluded_l1_codes': ['L14']}
    _atomic_json(OUT / 'label_mapping.json', maps)
    _atomic_json(OUT / 'graph_metadata.json', {'assembly_schema_version': 3, 'taxonomy_version': '2.0',
                 'annotation_sha256': source_hash, 'label_policy': 'Final supervision_enabled and l1_code only; masked y_l1=-1.',
                 'label_maps': maps, 'num_classes': 16, 'node_feature_dimension': 412, 'edge_feature_dimension': 6,
                 'edge_feature_names': list(EDGE_FEATURE_NAMES), 'graphs': graphs})
    write_csv(OUT / 'graph_manifest.csv', report)
    distribution = [{'l1_code': c, 'fields': counts[c], 'datasets': len(coverage[c])} for c in l1]
    write_csv(OUT / 'class_distribution.csv', distribution)
    _atomic_json(OUT / 'validation_summary.json', {'graphs': len(graphs), 'nodes': sum(g['node_count'] for g in graphs.values()),
                 'supervised': sum(counts.values()), 'unsupervised': sum(g['masked_label_count'] for g in graphs.values()),
                 'edges': sum(g['edge_count'] for g in graphs.values()), 'num_classes': 16,
                 'matches_verified_distribution': True, 'split_assignment': 'unassigned'})
    print(f'Validated {len(graphs)} graphs, {sum(counts.values())} supervised nodes: {OUT}', flush=True)


def validate_saved():
    meta = read_json(OUT / 'graph_metadata.json')
    rows = read_csv(VERIFIED / 'verified_semantic_annotations.csv')
    by_key = {(r['dataset_id'], r['field_name']): r for r in rows}
    expected = {r['l1_code']: (int(r['fields']), int(r['datasets']))
                for r in read_csv(VERIFIED / 'class_distribution.csv')}
    if meta['label_maps']['l1_code_to_index'] != L1_INDEX:
        raise ValueError('Saved mapping differs from the 16-class mapping')
    counts, coverage, seen = Counter(), defaultdict(set), set()
    nodes = supervised = edges = 0
    for did, g in meta['graphs'].items():
        names = g['field_names']; n = len(names)
        if len(set(names)) != n or len(g['node_ids']) != n:
            raise ValueError(f'Invalid saved node identities: {did}')
        with np.load(OUT / g['sample_file'], allow_pickle=False) as z:
            if z['x'].shape != (n, 412) or z['edge_attr'].shape != (n*(n-1), 6) or z['edge_index'].shape != (2, n*(n-1)):
                raise ValueError(f'Saved feature shape mismatch: {did}')
            if not np.isfinite(z['x']).all() or not np.isfinite(z['edge_attr']).all():
                raise ValueError(f'Non-finite saved features: {did}')
            if z['edge_index'].size and (z['edge_index'].min() < 0 or z['edge_index'].max() >= n):
                raise ValueError(f'Invalid saved edge index: {did}')
            flags = []; labels = []
            for name, node_id in zip(names, g['node_ids']):
                key = did, name
                if key in seen or key not in by_key or by_key[key]['node_id'] != node_id:
                    raise ValueError(f'Saved identity mismatch: {key}')
                seen.add(key); r = by_key[key]; flag = r['supervision_enabled'] == 'True'
                flags.append(flag); labels.append(L1_INDEX[r['l1_code']] if flag else -1)
                if flag:
                    counts[r['l1_code']] += 1; coverage[r['l1_code']].add(did)
            if not np.array_equal(z['y_l1'], labels) or not np.array_equal(z['label_mask_l1'], flags) or not np.array_equal(z['supervision_enabled'], flags):
                raise ValueError(f'Saved supervision differs from verified CSV: {did}')
            nodes += n; supervised += sum(flags); edges += z['edge_index'].shape[1]
    if seen != set(by_key) or nodes != 2946 or supervised != 2254 or len(meta['graphs']) != 224:
        raise ValueError('Saved graph coverage differs from verified input')
    for code, (n, d) in expected.items():
        if (counts[code], len(coverage[code])) != (n, d):
            raise ValueError(f'Saved class distribution differs for {code}')
    summary = {'graphs': len(meta['graphs']), 'nodes': nodes, 'supervised': supervised,
               'unsupervised': nodes-supervised, 'edges': edges, 'num_classes': 16,
               'matches_verified_distribution': True, 'saved_arrays_validated': True,
               'split_assignment': 'unassigned'}
    _atomic_json(OUT / 'validation_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if not args.validate_only:
        main()
    validate_saved()
