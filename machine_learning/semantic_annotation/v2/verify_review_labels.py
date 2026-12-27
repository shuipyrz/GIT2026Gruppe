"""Independent Pro review of REVIEW labels. Default is an offline preflight."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from machine_learning.semantic_annotation.v2 import annotate_fields as original
from machine_learning.semantic_annotation.v2.prompt_experiment import run_prompt_comparison as prompt

SOURCE = HERE / 'bulk_enhanced_224'
OUT = HERE / 'verified_pro_review'
MODEL = 'deepseek-v4-pro'
LIMIT = 5.0
# Official peak rates, USD / million tokens, with no cache discount.
INPUT_RATE, OUTPUT_RATE = 1.32, 3.96
BATCH = 12
VERSION = 'independent-pro-review-1'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def prior_cost():
    s = read_json(SOURCE / 'summary.json')
    return s['prior_experiment_peak_usd'] + s['peak_cost_usd']


def cost(usage):
    n, o = usage['prompt_tokens'], usage['completion_tokens']
    hit = usage.get('prompt_cache_hit_tokens', 0) or 0
    if not isinstance(hit, int) or not 0 <= hit <= n:
        hit = 0
    return ((n-hit)*INPUT_RATE + hit*0.044 + o*OUTPUT_RATE)/1e6


def system_prompt():
    # Reuse the enhanced semantic guidance. Replace only the verbose evidence
    # response contract with the compact contract needed for independent review.
    guidance = prompt.enhanced_system().split('Required response contract:', 1)[0]
    return guidance + '''
Independently classify only the supplied fields using the supplied taxonomy.
Dataset context is supporting evidence, never the field label itself. Compare
neighboring categories and consider actual values and schema. If evidence is
insufficient, return null for both codes. Do not invent codes.
Return only JSON: {"results":[{"dataset_id":"...","node_id":"...",
"field_name":"...","L1_code":"L01","L2_code":"L01.01"}]}.
Copy all identities exactly. Return one result per input field in input order.
Use a matching L1/L2 pair, or null for both if unclassifiable.
'''


def prepare():
    rows = read_csv(SOURCE / 'semantic_annotations.csv')
    datasets = read_json(SOURCE / 'enhanced_input.json')
    l1, l2, _ = original.load_taxonomy()
    tax = [{'code': a, 'name': v['name'],
            'subcategories': [[b, w['name']] for b, w in l2.items() if w['l1_code'] == a]}
           for a, v in l1.items()]
    index = {(r['dataset_id'], r['node_id']): r for r in rows}
    if len(index) != len(rows):
        raise ValueError('Duplicate field identities')
    plan, seen = [], set()
    for ds in datasets:
        fields = []
        for f in ds['fields']:
            key = ds['dataset_id'], str(f['node_id'])
            if key not in index or index[key]['field_name'] != f['field_name'] or key in seen:
                raise ValueError('Input identity mismatch')
            seen.add(key)
            if index[key]['review_status'] == 'REVIEW':
                fields.append({k: f[k] for k in ('node_id', 'field_name', 'data_type',
                    'feature_count', 'non_null_count', 'missing_count', 'missing_ratio', 'example_values')})
        for i in range(0, len(fields), BATCH):
            chunk = fields[i:i+BATCH]
            payload = {'dataset': {k: ds[k] for k in ('dataset_id', 'dataset_name',
                       'dataset_description', 'publisher', 'keywords', 'source_format', 'schema_context')},
                       'taxonomy': tax, 'fields': chunk}
            request = {'model': MODEL, 'temperature': 0, 'max_tokens': 100+80*len(chunk),
                       'extra_body': {'thinking': {'type': 'disabled'}},
                       'response_format': {'type': 'json_object'},
                       'messages': [{'role': 'system', 'content': system_prompt()},
                                    {'role': 'user', 'content': dump(payload)}]}
            plan.append({'id': f'{len(plan):04d}', 'keys': [(ds['dataset_id'], str(f['node_id']), f['field_name']) for f in chunk],
                         'request': request})
    if seen != set(index) or sum(len(b['keys']) for b in plan) != sum(r['review_status'] == 'REVIEW' for r in rows):
        raise ValueError('Review coverage mismatch')
    return rows, plan, l1, l2


def parse(content, batch, l1, l2):
    obj = json.loads(content)
    results = obj.get('results') if isinstance(obj, dict) else None
    if not isinstance(results, list) or len(results) != len(batch['keys']):
        raise ValueError('Invalid result count')
    out = []
    for item, key in zip(results, batch['keys']):
        if not isinstance(item, dict) or not {'dataset_id','node_id','field_name','L1_code','L2_code'} <= item.keys():
            raise ValueError('Missing result keys')
        if (item['dataset_id'], str(item['node_id']), item['field_name']) != key:
            raise ValueError('Identity mismatch')
        a, b = item['L1_code'], item['L2_code']
        if a is None and b is None:
            out.append({'l1': '', 'l2': ''})
        elif isinstance(a, str) and isinstance(b, str) and a in l1 and b in l2 and l2[b]['l1_code'] == a:
            out.append({'l1': a, 'l2': b})
        else:
            raise ValueError('Invalid taxonomy pair')
    return out


def execute(plan, l1, l2, fingerprint, resume_pending=False):
    OUT.mkdir(parents=True, exist_ok=True)
    state_path, ledger_path = OUT/'state.json', OUT/'usage_ledger.json'
    if state_path.exists() and read_json(state_path)['fingerprint'] != fingerprint:
        raise ValueError('Inputs or prompt changed; use a new output directory')
    write_json(state_path, {'fingerprint': fingerprint, 'model': MODEL, 'version': VERSION,
                            'prior_usd': prior_cost(), 'limit_usd': LIMIT,
                            'input_peak_rate': INPUT_RATE, 'output_peak_rate': OUTPUT_RATE})
    ledger = read_json(ledger_path) if ledger_path.exists() else []
    client = original.llm_client().with_options(max_retries=0)
    if MODEL not in {m.id for m in client.models.list().data}:
        raise RuntimeError('Pro model unavailable')
    predictions = {}
    for i, batch in enumerate(plan, 1):
        bid = batch['id']
        checkpoint = OUT/'checkpoints'/f'{bid}.json'
        existing = read_json(checkpoint) if checkpoint.exists() else None
        if existing and (existing['status'] == 'success' or not resume_pending):
            saved = existing
        else:
            saved = None
            previous = [r for r in ledger if r['batch'] == bid]
            first_attempt = max((r['attempt'] for r in previous), default=0) + 1
            for attempt in range(first_attempt, first_attempt + 3):
                request = batch['request']
                # UTF-8 bytes conservatively bound input tokens, plus protocol overhead.
                reserve = ((len(dump(request['messages']).encode('utf-8'))+512)*INPUT_RATE
                           + request['max_tokens']*OUTPUT_RATE)/1e6
                spent = prior_cost() + sum(r['usd'] for r in ledger)
                if spent + reserve > LIMIT:
                    raise RuntimeError(f'Budget guard: ${spent+reserve:.4f} exceeds ${LIMIT:.2f}')
                rec = {'batch': bid, 'attempt': attempt, 'usd': reserve, 'status': 'reserved'}
                ledger.append(rec)
                write_json(ledger_path, ledger)
                try:
                    response = client.chat.completions.create(**request)
                    raw = response.model_dump(mode='json')
                    write_json(OUT/'raw_responses'/f'{bid}_{attempt}.json', raw)
                    usage = raw.get('usage') or {}
                    if not all(isinstance(usage.get(k), int) for k in ('prompt_tokens','completion_tokens')):
                        raise RuntimeError('Missing usage; reservation retained')
                    rec.update(usage=usage, usd=cost(usage), model=raw.get('model'))
                    write_json(ledger_path, ledger)
                    choice = raw['choices'][0]
                    if choice.get('finish_reason') != 'stop':
                        raise ValueError('Incomplete response')
                    result = parse(choice['message']['content'], batch, l1, l2)
                    saved = {'results': result, 'status': 'success'}
                    rec['status'] = 'success'
                    write_json(checkpoint, saved)
                    write_json(ledger_path, ledger)
                    break
                except Exception as exc:
                    rec.update(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:300])
                    if getattr(exc, 'status_code', None) == 402:
                        # A rejected request has no completion or usage. Stop
                        # the run rather than retrying a global balance error.
                        rec.update(status='balance_rejected', usd=0.0)
                        write_json(ledger_path, ledger)
                        raise RuntimeError('Insufficient API balance; finalize existing results offline') from exc
                    write_json(ledger_path, ledger)
                    if getattr(exc, 'status_code', None) in (401, 403, 404):
                        raise RuntimeError('API authentication or model unavailable') from exc
                    if attempt < first_attempt + 2:
                        time.sleep(2**(attempt-first_attempt))
            if saved is None:
                errors = [r.get('error', '') for r in ledger if r['batch'] == bid]
                saved = {'status': 'failed', 'error': ' | '.join(errors) or 'Attempts exhausted'}
                write_json(checkpoint, saved)
        if saved['status'] == 'success':
            if len(saved['results']) != len(batch['keys']):
                raise ValueError('Invalid checkpoint')
            for key, result in zip(batch['keys'], saved['results']):
                predictions[key[:2]] = {**result, 'status': 'success'}
        else:
            for key in batch['keys']:
                predictions[key[:2]] = {'l1': '', 'l2': '', 'status': 'failed', 'error': saved['error']}
        if i % 25 == 0:
            print(f'Review batches {i}/{len(plan)}', flush=True)
    return predictions, ledger


def publish(rows, predictions, ledger, l1, l2):
    result, counts = [], Counter()
    for r in rows:
        key = r['dataset_id'], r['node_id']
        p = predictions.get(key, {})
        status = r['review_status']
        if status == 'SUGGESTED':
            outcome, keep = 'retained_suggested', True
        elif status == 'UNLABELED':
            outcome, keep = 'original_unlabeled', False
        elif status == 'REVIEW':
            if p.get('status') == 'not_requested':
                outcome, keep = 'review_not_requested', False
            elif p.get('status') != 'success':
                outcome, keep = 'review_failed', False
            elif not p.get('l1'):
                outcome, keep = 'review_unlabeled', False
            elif p['l1'] == r['l1_code']:
                outcome, keep = 'l1_agree', True
            else:
                outcome, keep = 'l1_disagree', False
        else:
            raise ValueError('Unexpected original status')
        counts[outcome] += 1
        a, b = (r['l1_code'], r['l2_code']) if keep else ('', '')
        # Standard graph columns carry only final supervision. Original and
        # second-pass codes remain separate and L2 is never considered verified.
        result.append({**r, 'original_l1_code': r['l1_code'], 'original_l2_code': r['l2_code'],
                       'original_review_status': status, 'second_l1_code': p.get('l1',''),
                       'second_l2_code': p.get('l2',''), 'verification_status': outcome,
                       'verification_error': p.get('error',''), 'supervision_enabled': keep,
                       'l2_verified': False,
                       'l1_code': a, 'l1_name': l1[a]['name'] if a else '',
                       'l2_code': b, 'l2_name': l2[b]['name'] if b else '',
                       'review_status': status if keep else 'UNLABELED'})
    with (OUT/'verified_semantic_annotations.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    distribution = [{'l1_code': a, 'l1_name': l1[a]['name'],
                     'fields': sum(r['l1_code'] == a for r in result),
                     'datasets': len({r['dataset_id'] for r in result if r['l1_code'] == a})} for a in l1]
    with (OUT/'class_distribution.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(distribution[0])); w.writeheader(); w.writerows(distribution)
    measured = [r['usage'] for r in ledger if 'usage' in r]
    summary = {'fields': len(result), 'datasets': len({r['dataset_id'] for r in result}),
               'review_fields': len(predictions),
               'successful_second_classifications': sum(p['status'] == 'success' for p in predictions.values()),
               'outcomes': dict(counts),
               'supervised_fields': sum(r['supervision_enabled'] for r in result),
               'api_attempts': len(ledger), 'request_statuses': dict(Counter(r['status'] for r in ledger)),
               'input_tokens': sum(u['prompt_tokens'] for u in measured),
               'output_tokens': sum(u['completion_tokens'] for u in measured),
               'review_cost_usd': sum(r['usd'] for r in ledger),
               'prior_cost_usd': prior_cost(), 'cumulative_cost_usd': prior_cost()+sum(r['usd'] for r in ledger),
               'distribution': distribution}
    write_json(OUT/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k != 'distribution'}, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--resume-pending', action='store_true', help='Retry failed checkpoints and process unrequested batches only')
    ap.add_argument('--finalize-existing', action='store_true', help='Publish checkpoints without any API calls')
    args = ap.parse_args()
    rows, plan, l1, l2 = prepare()
    fingerprint = hashlib.sha256(dump({'version': VERSION, 'rows': rows, 'plan': plan}).encode()).hexdigest()
    input_bound = sum(len(dump(b['request']['messages']).encode('utf-8'))+512 for b in plan)
    output_bound = sum(b['request']['max_tokens'] for b in plan)
    # Planning heuristic for mixed JSON/English/German: two UTF-8 bytes per
    # input token. The per-request guard separately reserves one per byte.
    estimated_input = math.ceil(input_bound / 2)
    estimate = (estimated_input*INPUT_RATE + output_bound*OUTPUT_RATE)/1e6
    print(json.dumps({'model': MODEL, 'review_fields': sum(len(b['keys']) for b in plan),
                      'requests': len(plan), 'prior_usd': prior_cost(),
                      'estimated_input_tokens': estimated_input, 'output_token_cap': output_bound,
                      'conservative_plan_usd': estimate, 'budget_usd': LIMIT}, indent=2), flush=True)
    if args.finalize_existing:
        state = read_json(OUT/'state.json')
        if state['fingerprint'] != fingerprint:
            raise ValueError('Inputs or prompt changed')
        ledger = read_json(OUT/'usage_ledger.json')
        # Older attempts rejected with HTTP 402 were only reservations. They
        # have no usage and were explicitly rejected before inference.
        for rec in ledger:
            if 'usage' not in rec and ('Error code: 402' in rec.get('error', '') or rec['status'] == 'balance_rejected'):
                rec.update(status='balance_rejected', usd=0.0)
        write_json(OUT/'usage_ledger.json', ledger)
        predictions = {}
        for batch in plan:
            cp = OUT/'checkpoints'/f"{batch['id']}.json"
            if cp.exists():
                saved = read_json(cp)
            else:
                saved = {'status': 'not_requested', 'error': 'Not requested: API balance exhausted'}
            if saved['status'] == 'success':
                if len(saved['results']) != len(batch['keys']):
                    raise ValueError('Invalid checkpoint')
                for key, result in zip(batch['keys'], saved['results']):
                    predictions[key[:2]] = {**result, 'status': 'success'}
            else:
                for key in batch['keys']:
                    predictions[key[:2]] = {'l1': '', 'l2': '', 'status': saved['status'],
                                           'error': saved.get('error', 'Review failed')}
        publish(rows, predictions, ledger, l1, l2)
        return
    if not args.execute:
        return
    if prior_cost()+estimate > LIMIT and not (OUT/'usage_ledger.json').exists():
        raise RuntimeError('Conservative full-plan estimate exceeds budget')
    predictions, ledger = execute(plan, l1, l2, fingerprint, resume_pending=args.resume_pending)
    publish(rows, predictions, ledger, l1, l2)


if __name__ == '__main__':
    main()
