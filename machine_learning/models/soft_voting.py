"""Validation-only, equal-weight voting for the fixed verified-224 runs."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from machine_learning.models import train_verified_224 as v
from machine_learning.models.mlp_preprocessing import load_parameters

ROOT = Path(__file__).parent
BASE = v.RUNS / 'run_20261226T220758_450382Z'
FIFTH = ROOT / 'gnn_mlp_runs/verified-224/run_20261227_180103'
MODELS = {
    'pure_mlp': (v.NodeMLP, v.MLP_CFG, v.mlp_forward),
    'pure_gnn': (v.PureGNN, v.GNN_CFG, v.gnn_forward),
    'staged_correction': (v.GNNCorrection, v.CORR_CFG, v.correction_forward),
    'joint': (v.MLPGNN, v.GNN_CFG, v.gnn_forward),
    'gnn_mlp': (v.GNNMLP, v.GNN_CFG, v.gnn_forward),
}
GROUPS = {'A': ['pure_gnn', 'gnn_mlp'], 'B': ['pure_mlp', 'pure_gnn', 'gnn_mlp'],
          'C': list(MODELS)}
KEYS = ['loss', 'accuracy', 'macro_f1', 'weighted_f1']
NAMES = ['Pure MLP', 'Pure GNN', 'Staged MLP + GNN', 'Joint MLP + GNN', 'GNN-MLP',
         'Ensemble A', 'Ensemble B', 'Ensemble C']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def restore(name, cls, cfg, sources):
    folder = (FIFTH if name == 'gnn_mlp' else BASE) / name
    path = folder / 'best_model.pt'
    model, epoch = v.restore(path, cls, cfg)
    history = v.read_csv(folder / 'training_history.csv')
    minimum = int(min(history, key=lambda r: float(r['validation_loss']))['epoch'])
    target = int(max(history, key=lambda r: float(r['validation_macro_f1']))['epoch']) if name == 'joint' else minimum
    check(epoch == target == read(folder/'complete.json')['best_epoch'], name+' selection')
    sources[name] = dict(path=str(path.relative_to(ROOT)), sha256=v.sha(path),
                         epoch=epoch, min_loss_epoch=minimum, selection=read(folder/'complete.json')['selection'])
    return model.eval()


def save(out, name, probs, metrics):
    folder = out/name
    check(torch.isfinite(probs).all() and torch.allclose(probs.sum(1), torch.ones_like(probs[:,0])),
          name+' probability normalization')
    v.write_json(folder/'validation_metrics.json', metrics)
    v.write_csv(folder/'per_class.csv', metrics['per_class'])
    v.write_csv(folder/'confusion_matrix.csv', [
        {'true_class': code, **dict(zip(v.CODES, row))}
        for code, row in zip(v.CODES, metrics['confusion_matrix'])])
    v.write_csv(folder/'probabilities.csv', [
        {'row_id': i, 'prediction': v.CODES[int(row.argmax())], **dict(zip(v.CODES, row.tolist()))}
        for i, row in enumerate(probs)])
    return {'model': name, **{k: metrics[k] for k in KEYS}}


@torch.inference_mode()
def run(out, allow_joint):
    torch.set_num_threads(1)
    manifest = v.SPLIT_DIR/'graph_split_manifest.csv'
    mapping = dict(zip(v.CODES, range(v.NCLASS)))
    hashes = dict(manifest_sha256=v.sha(manifest), groups_sha256=v.sha(v.SPLIT_DIR/'graph_groups.csv'),
                  metadata_sha256=v.sha(v.GRAPH_DIR/'graph_metadata.json'))
    for root in (BASE, FIFTH):
        cfg = read(root/'run_config.json')
        check(all(cfg[k] == val for k,val in hashes.items()) and cfg['mapping'] == mapping, str(root))
    params = load_parameters(BASE/'preprocessing.json')
    for root in (BASE/'pure_mlp', BASE/'staged_final_mlp', FIFTH):
        check(load_parameters(root/'preprocessing.json') == params, 'preprocessing mismatch')
    data = v.load_graph_dataset(v.GRAPH_DIR, manifest, v.GRAPH_DIR/'graph_metadata.json')
    raw = data.get_split('validation')
    check(data.l1_code_to_index == mapping and len(raw) == len({g.dataset_id for g in raw}) == 34, 'validation split')
    graphs = v.processed(raw, params)
    nodes = [dict(row_id=i, dataset_id=g.dataset_id, node=j, field=g.field_names[j],
                  supervised=bool(g.label_mask_l1[j]), label=v.CODES[int(g.y_l1[j])] if g.label_mask_l1[j] else '')
             for i,(g,j) in enumerate((g,j) for g in graphs for j in range(len(g.field_names)))]
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    v.write_csv(out/'nodes.csv', nodes)
    sources, cache, rows = {}, {}, []
    staged = restore('staged_final_mlp', v.NodeMLP, v.MLP_CFG, sources)
    correction = v.load_logits(raw, BASE/'staged_logits/validation', 'validation')
    for g,c in zip(graphs, correction):
        logits = staged(g.x)
        check(g.dataset_id == c.dataset_id and g.field_names == c.field_names and
              torch.equal(logits,c.mlp_logits), 'staged input mismatch')
    for name,(cls,cfg,forward) in MODELS.items():
        model = restore(name, cls, cfg, sources)
        inputs = correction if name == 'staged_correction' else graphs
        outputs = {g.dataset_id: forward(model,g) for g in inputs}
        metrics = v.metrics(model, graphs, lambda _,g: outputs[g.dataset_id], detailed=True)
        reference = read((FIFTH if name == 'gnn_mlp' else BASE)/name/'validation_metrics.json')
        check(metrics == reference, name+' validation mismatch: '+str({k:metrics[k] for k in KEYS}))
        cache[name] = torch.cat([outputs[g.dataset_id] for g in graphs]).double().softmax(1)
        rows.append(save(out,name,cache[name],metrics))
        print(name, 'verified', flush=True)
    groups = {k:m for k,m in GROUPS.items() if k != 'C' or allow_joint or
              sources['joint']['epoch'] == sources['joint']['min_loss_epoch']}
    v.write_json(out/'config.json', dict(**hashes, mapping=mapping, checkpoints=sources,
                 preprocessing_sha256=v.sha(BASE/'preprocessing.json'), groups=groups,
                 weights='equal', split='validation', loss='mean negative log probability',
                 all_reference_metrics_verified=True, joint_macro_f1_allowed=allow_joint))
    mask = torch.cat([g.label_mask_l1 for g in graphs])
    labels = torch.cat([g.y_l1 for g in graphs])[mask]
    for key,members in groups.items():
        probs = torch.stack([cache[m] for m in members]).mean(0)
        logp = probs.log()
        chunks = dict(zip([g.dataset_id for g in graphs], logp.split([len(g.y_l1) for g in graphs])))
        metrics = v.metrics(model, graphs, lambda _,g: chunks[g.dataset_id], detailed=True)
        metrics['loss'] = torch.nn.functional.nll_loss(logp[mask],labels).item()
        rows.append(save(out,'Ensemble '+key,probs,metrics))
    v.write_csv(out/'comparison.csv',rows)
    plot(out,rows)


def plot(out,rows):
    im = Image.new('RGB',(1520,970),'#eff4f8')
    d = ImageDraw.Draw(im)
    def label(x,y,t,size=21,bold=False):
        font = ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size)
        d.text((x,y),t,font=font,fill='#182e44',anchor='lm')
    label(38,42,'Verified-224   /   Validation   •   Equal-weight soft voting',34,True)
    for i,(k,title) in enumerate(zip(KEYS,['Loss  (lower is better)','Accuracy','Macro-F1','Weighted-F1'])):
        x,y = 25+i%2*745, 85+i//2*418
        d.rounded_rectangle((x,y,x+723,y+402),16,'white')
        label(x+20,y+35,title,25,True)
        scale = max(r[k] for r in rows)*1.05
        for j,r in enumerate(rows):
            cy = y+84+j*40
            label(x+20,cy,NAMES[j],19)
            d.rectangle((x+220,cy-10,x+220+385*r[k]/scale,cy+10),
                        '#087c72' if j>=5 else '#5074a2')
            label(x+618,cy,format(r[k],'.4f' if i==0 else '.2%'),19)
    note = 'Ensemble C is supplementary. ' if len(rows) == 8 else ''
    label(38,944,note+'Joint checkpoint: highest validation Macro-F1 (epoch 87). Other checkpoints: lowest validation loss.',19)
    im.save(out/'comparison.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-joint-macro-f1',action='store_true')
    args = parser.parse_args()
    run(ROOT/'soft_voting_runs'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'),
        args.allow_joint_macro_f1)
