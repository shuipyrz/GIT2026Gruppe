"""Group the verified 224 graphs and split whole groups reproducibly."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from machine_learning.graph_assembly.assemble_verified_graphs import (
    ROOT, OUT as GRAPH_DIR, VERIFIED, L1_CODES, read_csv, read_json, write_csv, validate_saved,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / 'verified_224'
PREVIOUS = HERE / 'graph_groups.csv'
INPUT = ROOT / 'machine_learning/semantic_annotation/v2/bulk_enhanced_224/enhanced_input.json'
SEED = 20261215
SPLITS = ('train', 'validation', 'test')
RATIOS = np.array([.70, .15, .15])

# Named product families used by the previous grouping, plus explicit products
# and versioned statistical series found in the expanded catalogue.
FAMILIES = [
    ('KUEK5', r'\bkuek5\b'), ('INFO_BF', r'infoportal barrierefreiheit'),
    ('WRRL_OWK', r'^wrrl:.*\bowk\b'), ('INSPIRE_SN', r'^inspire sn\b'),
    ('HWRK', r'^hochwasserrisikokarte\b'), ('HWPV_DRESDEN', r'^plan hochwasservorsorge dresden'),
    ('KALT_VOLUME', r'^(spezifischer )?kaltluftvolumenstrom\b'),
    ('SKN', r'^strassenknotennetz\b'),
    ('DRESDEN_POP_OD', r'\bod_bevölkerung\b|\bod_bevölkerung\b'),
    ('DRESDEN_UNEMPLOYMENT_MD1', r'^arbeitslose .*\(md1\)'),
    ('DRESDEN_TAX', r'^steuerstatistik dresden'),
    ('DRESDEN_ENTERPRISE_STALA', r'^unternehmen - register stala'),
    ('DRESDEN_BUILDING_ACTIVITY', r'^bautätigkeit .*od_bauen_wohnen'),
    ('DRESDEN_MOBILITY_POINTS', r'^mobilitätspunkte\b'),
    ('DRESDEN_CYCLE_ROUTES', r'^(massnahmen des radverkehrskonzeptes|routenanpassungen zum radverkehrskonzept|hauptradrouten|wegweisungsnetz rad)\b'),
    ('DRESDEN_ROAD_NETWORK', r'^(öffentliche verkehrswege|verkehrswege|beschriftung - verkehrswege)\b'),
    ('DRESDEN_WATER_TEMP', r'^\d{4}: temperatur .* (wasserspiegel|grundwasserleitersohle)'),
    ('DRESDEN_WIND', r'^mittlere windgeschwindigkeit|^mittlere windrichtungshäufigkeitsverteilung'),
    ('LEIPZIG_BUILDING_ANNUAL', r'^(gebäudebestand|baufertigstellungen|baugenehmigungen) \(jahreszahlen, kleinräumig\)'),
]


def norm(s):
    return unicodedata.normalize('NFKC', s).casefold().strip()


def title_key(s):
    s = re.sub(r'\b(?:19|20)\d{2}(?:ff)?\b', ' ', norm(s))
    return ' '.join(re.findall(r'[\w]+', s))


def schema_key(names):
    return {re.sub(r'\b(?:19|20)\d{2}\b', 'YEAR', norm(n)) for n in names}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


class Union:
    def __init__(self, ids):
        self.parent = {i: i for i in ids}
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]; x = self.parent[x]
        return x
    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def group_graphs():
    meta = read_json(GRAPH_DIR / 'graph_metadata.json')['graphs']
    inputs = {d['dataset_id']: d for d in read_json(INPUT)}
    if set(meta) != set(inputs) or len(meta) != 224:
        raise ValueError('Graph/input catalogue mismatch')
    ids = sorted(meta); uf = Union(ids); evidence = []
    def join(a, b, why):
        if a != b:
            uf.join(a, b); evidence.append({'dataset_a': a, 'dataset_b': b, 'reason': why})
    old = [r for r in read_csv(PREVIOUS) if r['dataset_id'] in meta]
    for column in ('group_id', 'series_group_id', 'sha256'):
        first = {}
        for r in old:
            value = r[column].strip()
            if value:
                if value in first: join(first[value], r['dataset_id'], f'previous {column}: {value}')
                else: first[value] = r['dataset_id']
    for column, values in (
        ('source SHA256', {i: meta[i]['source_csv_sha256'] for i in ids}),
        ('named family', {}),
    ):
        if column == 'named family':
            for label, pattern in FAMILIES:
                members = [i for i in ids if re.search(pattern, norm(inputs[i]['dataset_name']))]
                for i in members[1:]: join(members[0], i, f'family: {label}')
        else:
            first = {}
            for i, value in values.items():
                if value in first: join(first[value], i, column)
                else: first[value] = i
    # Dresden block-surface products share a specific cadastral schema.
    block = [i for i in ids if norm(inputs[i].get('publisher', '')) == 'stadt dresden'
             and ({'blocknr', 'obj_id', 'kattime_brutto', 'sst_liste'} <= schema_key(inputs[i]['schema_context'])
                  or (norm(inputs[i]['dataset_name']) == 'bruttoblöcke'
                      and {'blocknr', 'obj_id', 'sst'} <= schema_key(inputs[i]['schema_context'])
                      and 'basisblockkarte' in norm(inputs[i].get('dataset_description') or '')))]
    for i in block[1:]: join(block[0], i, 'Dresden block-surface cadastral schema')
    # The catalogue uses the same specific product description for multiple
    # layers, including layers whose short title omits the product name.
    product_descriptions = defaultdict(list)
    for i in ids:
        d = ' '.join(norm(inputs[i].get('dataset_description') or '').split())
        title = norm(inputs[i]['dataset_name'])
        cold_air = 'kaltluftzufluss aus dem umland' in d and ('kaltluftgeschwindigkeit' in title or 'kaltluftvolumenstrom' in title)
        flood_plan = 'plan hochwasservorsorge' in d and title in {'an der elbe', 'an der weisseritz und dem lockwitzbach',
                     'an gewässern zweiter ordnung', 'im abwassersystem', 'im grundwasser'}
        if cold_air or flood_plan:
            product_descriptions[(norm(inputs[i].get('publisher') or ''), d)].append(i)
    for members in product_descriptions.values():
        for i in members[1:]: join(members[0], i, 'same specific product description and publisher')
    titles = {i: title_key(inputs[i]['dataset_name']) for i in ids}
    schemas = {i: schema_key(inputs[i]['schema_context']) for i in ids}
    for pos, a in enumerate(ids):
        for b in ids[pos+1:]:
            same_pub = bool(inputs[a].get('publisher')) and norm(inputs[a]['publisher']) == norm(inputs[b]['publisher'])
            similarity = jaccard(schemas[a], schemas[b])
            if titles[a] and titles[a] == titles[b] and (same_pub or similarity >= .65):
                join(a, b, 'same normalized title and publisher/schema')
            elif same_pub and similarity >= .80:
                ta, tb = set(titles[a].split()), set(titles[b].split())
                generic = {'jahreszahlen', 'kleinräumig', 'stand', 'gesamt', 'planung', 'dresden', 'leipzig'}
                ratio = SequenceMatcher(None, titles[a], titles[b]).ratio()
                shared = (ta & tb) - generic
                if len(shared) >= 2 and ratio >= .75:
                    join(a, b, 'similar title and field schema, same publisher')
                elif ratio >= .70 and any(len(word) >= 8 for word in shared):
                    join(a, b, 'specific shared title term and near-identical schema, same publisher')
    components = defaultdict(list)
    for i in ids: components[uf.find(i)].append(i)
    groups = {}
    for members in components.values():
        gid = ('SINGLE_' + members[0]) if len(members) == 1 else 'GROUP_' + hashlib.sha256('|'.join(members).encode()).hexdigest()[:12]
        groups[gid] = members
    return groups, evidence, meta, inputs


def choose_split(groups, meta, annotations):
    codes = list(L1_CODES); index = {c: i for i, c in enumerate(codes)}
    gids = sorted(groups)
    sizes = np.array([len(groups[g]) for g in gids], dtype=float)
    vectors = np.zeros((len(gids), len(codes)), dtype=float)
    for j, g in enumerate(gids):
        for did in groups[g]:
            for r in annotations[did]:
                if r['supervision_enabled'] == 'True': vectors[j, index[r['l1_code']]] += 1
    totals = vectors.sum(axis=0)
    if np.any(totals == 0): raise ValueError('An effective class has no supervised nodes')
    target_n = sizes.sum()*RATIOS; target_c = RATIOS[:, None]*totals
    def score(ns, cs):
        size_error = np.sum(((ns-target_n)/target_n)**2)*12
        class_error = np.mean(((cs-target_c)/np.maximum(target_c, 3))**2)*3
        missing_train = np.sum(cs[0] == 0)*1000
        missing_eval = np.sum(cs[1:] == 0)*2
        return float(size_error + class_error + missing_train + missing_eval)
    rng = random.Random(SEED); best = None; best_score = float('inf')
    for trial in range(500):
        order = list(range(len(gids))); rng.shuffle(order)
        order.sort(key=lambda j: -(sizes[j]*rng.uniform(.6, 1.4) + np.sum(vectors[j] > 0)*rng.uniform(0, .8)))
        ns = np.zeros(3); cs = np.zeros((3, len(codes))); assignment = np.full(len(gids), -1, dtype=int)
        for j in order:
            choices = []
            for s in range(3):
                ns[s] += sizes[j]; cs[s] += vectors[j]
                # Partial objective uses continuous distance to target and rewards coverage.
                cost = np.sum(((ns-target_n)/target_n)**2)*12 + np.mean(((cs-target_c)/np.maximum(target_c, 3))**2)*3
                cost -= np.sum(cs[0] > 0)*.8 + np.sum(cs[1:] > 0)*.10
                choices.append(float(cost) + rng.random()*.025)
                ns[s] -= sizes[j]; cs[s] -= vectors[j]
            s = int(np.argmin(choices)); assignment[j] = s; ns[s] += sizes[j]; cs[s] += vectors[j]
        value = score(ns, cs)
        for _ in range(3):
            changed = False; order = list(range(len(gids))); rng.shuffle(order)
            for j in order:
                old = assignment[j]; best_s = old; local = value
                ns[old] -= sizes[j]; cs[old] -= vectors[j]
                for s in range(3):
                    ns[s] += sizes[j]; cs[s] += vectors[j]; candidate = score(ns, cs)
                    if candidate < local - 1e-10: local, best_s = candidate, s
                    ns[s] -= sizes[j]; cs[s] -= vectors[j]
                ns[best_s] += sizes[j]; cs[best_s] += vectors[j]; assignment[j] = best_s
                if best_s != old: changed = True; value = local
            if not changed: break
        if value < best_score: best_score, best = value, assignment.copy()
    result = {g: SPLITS[int(best[j])] for j, g in enumerate(gids)}
    train_counts = sum((vectors[j] for j, g in enumerate(gids) if result[g] == 'train'), np.zeros(len(codes)))
    if np.any(train_counts == 0): raise ValueError('Could not cover all classes in training without splitting groups')
    return result


def main(inspect=False):
    groups, evidence, meta, inputs = group_graphs()
    if inspect:
        for gid, members in sorted(groups.items(), key=lambda x: (-len(x[1]), x[0])):
            if len(members) > 1:
                print(f'\n{gid} ({len(members)})')
                for i in members: print('  ', inputs[i]['dataset_name'])
        print(f'Groups {len(groups)}, multi {sum(len(m)>1 for m in groups.values())}')
        return
    validate_saved()
    annotations = defaultdict(list)
    for r in read_csv(VERIFIED / 'verified_semantic_annotations.csv'): annotations[r['dataset_id']].append(r)
    splits = choose_split(groups, meta, annotations)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, group_rows, statistics = [], [], []
    for gid, members in sorted(groups.items()):
        for did in members:
            row = {'dataset_id': did, 'dataset_name': meta[did]['dataset_name'], 'split': splits[gid],
                   'group_id': gid, 'series_group_id': gid if len(members)>1 else ''}
            manifest.append(row)
            group_rows.append({**row, 'group_size': len(members), 'origin': meta[did]['origin'],
                               'source_sha256': meta[did]['source_csv_sha256']})
    if len({r['dataset_id'] for r in manifest}) != 224: raise ValueError('Duplicate graph assignment')
    if any(len({r['split'] for r in manifest if r['group_id'] == g}) != 1 for g in groups):
        raise ValueError('Group leakage')
    for split in SPLITS:
        ids = {r['dataset_id'] for r in manifest if r['split'] == split}
        selected = [r for i in ids for r in annotations[i]]
        counts = Counter(r['l1_code'] for r in selected if r['supervision_enabled'] == 'True')
        coverage = {c: len({r['dataset_id'] for r in selected if r['supervision_enabled'] == 'True' and r['l1_code'] == c}) for c in L1_CODES}
        statistics.append({'split': split, 'graphs': len(ids), 'ratio': len(ids)/224, 'nodes': len(selected),
                           'supervised': sum(counts.values()), 'unsupervised': len(selected)-sum(counts.values()),
                           **{f'{c}_nodes': counts[c] for c in L1_CODES},
                           **{f'{c}_graphs': coverage[c] for c in L1_CODES}})
    write_csv(OUT/'graph_split_manifest.csv', sorted(manifest, key=lambda r:r['dataset_id']))
    write_csv(OUT/'graph_groups.csv', group_rows)
    write_csv(OUT/'group_evidence.csv', evidence)
    series = []
    for gid, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        member_set = set(members)
        reasons = sorted({e['reason'] for e in evidence if e['dataset_a'] in member_set and e['dataset_b'] in member_set})
        series.append({'group_id': gid, 'graph_count': len(members), 'split': splits[gid],
                       'origins': '|'.join(sorted({meta[i]['origin'] for i in members})),
                       'evidence': '; '.join(reasons), 'representative_title': inputs[members[0]]['dataset_name']})
    write_csv(OUT/'series_summary.csv', series)
    write_csv(OUT/'split_statistics.csv', statistics)
    summary = {'seed': SEED, 'graphs': len(manifest), 'groups': len(groups),
               'series_or_duplicate_groups': {g: len(m) for g,m in groups.items() if len(m)>1},
               'singletons': sum(len(m)==1 for m in groups.values()),
               'cross_origin_groups': sum(len({meta[i]['origin'] for i in m}) > 1 for m in groups.values()),
               'cross_split_group_count': 0,
               'training_missing_classes': [c for c in L1_CODES if statistics[0][f'{c}_nodes']==0],
               'splits': statistics, 'graph_dir': str(GRAPH_DIR)}
    (OUT/'split_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('series_or_duplicate_groups','splits')}, indent=2))
    print('Splits:', [(s['split'],s['graphs'],s['nodes'],s['supervised']) for s in statistics])


def validate_split():
    from machine_learning.training_data.loader import load_graph_dataset
    manifest = read_csv(OUT/'graph_split_manifest.csv')
    groups = read_csv(OUT/'graph_groups.csv')
    evidence = read_csv(OUT/'group_evidence.csv')
    by_id = {r['dataset_id']: r for r in manifest}
    if len(by_id) != 224 or len(manifest) != 224 or {r['dataset_id'] for r in groups} != set(by_id):
        raise ValueError('Split/group manifest coverage mismatch')
    group_splits, hash_splits = defaultdict(set), defaultdict(set)
    for row in groups:
        assignment = by_id[row['dataset_id']]
        if (row['group_id'], row['split']) != (assignment['group_id'], assignment['split']):
            raise ValueError('Group and split manifests disagree')
        group_splits[row['group_id']].add(row['split'])
        hash_splits[row['source_sha256']].add(row['split'])
    crossing = sum(len(s) > 1 for s in group_splits.values())
    hash_crossing = sum(len(s) > 1 for s in hash_splits.values())
    evidence_crossing = sum(by_id[e['dataset_a']]['split'] != by_id[e['dataset_b']]['split'] for e in evidence)
    if crossing or hash_crossing or evidence_crossing:
        raise ValueError('Cross-split group, duplicate, or evidence link')
    data = load_graph_dataset(GRAPH_DIR, OUT/'graph_split_manifest.csv', GRAPH_DIR/'graph_metadata.json')
    report = data.validation_report
    stats = {r['split']: r for r in read_csv(OUT/'split_statistics.csv')}
    for split, result in report['split_summary'].items():
        row = stats[split]
        for key, actual in (('graphs',result['graph_count']), ('nodes',result['node_count']),
                            ('supervised',result['supervised_node_count'])):
            if int(row[key]) != actual: raise ValueError(f'Split count mismatch: {split}/{key}')
        for code in L1_CODES:
            if int(row[code+'_nodes']) != result['l1_node_counts'][code] or int(row[code+'_graphs']) != result['l1_graph_counts'][code]:
                raise ValueError(f'Split class mismatch: {split}/{code}')
    missing = [c for c,n in report['split_summary']['train']['l1_node_counts'].items() if n == 0]
    if missing: raise ValueError(f'Training classes missing: {missing}')
    result = {**report, 'cross_split_group_count': crossing, 'cross_split_duplicate_hash_count': hash_crossing,
              'cross_split_evidence_link_count': evidence_crossing, 'training_missing_classes': missing,
              'seed': SEED}
    (OUT/'loader_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(f"Loader validation passed: {len(data.graphs)} graphs; cross-split groups {crossing}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspect-groups', action='store_true')
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if args.validate_only:
        validate_split()
    else:
        main(args.inspect_groups)
