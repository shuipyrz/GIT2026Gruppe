"""Train the four existing models on the fixed verified-224 split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from machine_learning.models.mlp_gnn import NodeMLP, GNNCorrection, MLPGNN
from machine_learning.models.pure_gnn import PureGNN
from machine_learning.models.gnn_mlp import GNNMLP
from machine_learning.models.mlp_preprocessing import fit_parameters, transform, save_parameters
from machine_learning.models import train_pure_gnn as pure, train_gnn_correction as correction
from machine_learning.models import train_mlp_gnn_joint as joint, train_mlp_oof as oof
from machine_learning.models.train_mlp_final_early_stopping import _supervised_arrays, _measure
from machine_learning.training_data import load_graph_dataset

ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT/'machine_learning/graph_assembly/output_verified_224'
SPLIT_DIR = ROOT/'machine_learning/graph_split_analysis/verified_224'
RUNS = Path(__file__).resolve().parent/'verified_224_runs'
SEED = 20261215
NCLASS = 16
LR = .001
MLP_CFG = {'input_dim': 412, 'hidden_dim': 64, 'num_classes': NCLASS}
GNN_CFG = {'input_dim': 412, 'edge_dim': 6, 'hidden_dim': 64, 'num_layers': 2, 'num_classes': NCLASS}
CORR_CFG = {k:v for k,v in GNN_CFG.items() if k != 'input_dim'}
CODES = [f'L{i:02d}' for i in range(1,18) if i != 14]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def processed(graphs, params):
    return [replace(g, x=torch.from_numpy(transform(g.x, params))) for g in graphs]


def metrics(model, graphs, forward, detailed=False):
    model.eval(); loss = 0.; count = 0; cm = torch.zeros((NCLASS,NCLASS), dtype=torch.long)
    with torch.no_grad():
        for g in graphs:
            mask = g.label_mask_l1
            if not mask.any(): continue
            logits = forward(model,g)
            if tuple(logits.shape) != (len(g.y_l1), NCLASS): raise ValueError('Invalid logit shape')
            selected, y = logits[mask], g.y_l1[mask]
            loss += float(F.cross_entropy(selected,y,reduction='sum')); count += len(y)
            cm += torch.bincount(y*NCLASS+selected.argmax(1), minlength=NCLASS*NCLASS).reshape(NCLASS,NCLASS)
    if not count: raise ValueError('No supervised nodes')
    tp = cm.diag().numpy(); support = cm.sum(1).numpy(); predicted = cm.sum(0).numpy()
    precision = np.divide(tp,predicted,out=np.zeros(NCLASS),where=predicted!=0)
    recall = np.divide(tp,support,out=np.zeros(NCLASS),where=support!=0)
    f1 = np.divide(2*precision*recall,precision+recall,out=np.zeros(NCLASS),where=(precision+recall)!=0)
    result = {'loss':loss/count, 'accuracy':float(tp.sum()/count), 'macro_f1':float(f1.mean()),
              'weighted_f1':float(np.dot(f1,support)/count), 'supervised_nodes':count}
    if detailed:
        result['per_class'] = [{'class_id':c, 'precision':float(precision[i]), 'recall':float(recall[i]),
                                'f1_score':float(f1[i]), 'support':int(support[i])} for i,c in enumerate(CODES)]
        result['confusion_matrix'] = cm.tolist()
    return result


def mlp_forward(model,g): return model(g.x)
def gnn_forward(model,g): return model(g.x,g.edge_index,g.edge_attr)
def correction_forward(model,g): return g.mlp_logits + model(g.mlp_logits,g.edge_index,g.edge_attr)


def save_checkpoint(path, model, config, epoch, selection, value):
    torch.save({'model_state_dict':model.state_dict(), 'model_config':config, 'selected_epoch':epoch,
                'selection_metric':selection, 'validation_value':float(value),
                'l1_code_to_index':{c:i for i,c in enumerate(CODES)}}, path)


def restore(path, cls, config):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['model_config'] != config or ckpt['l1_code_to_index'] != {c:i for i,c in enumerate(CODES)}:
        raise ValueError('Checkpoint schema mismatch')
    model = cls(**config); model.load_state_dict(ckpt['model_state_dict']); model.eval()
    return model, ckpt['selected_epoch']


def train_mlp(folder, train_raw, val_raw, params):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'best_model.pt'
    if (folder/'complete.json').exists(): return restore(path,NodeMLP,MLP_CFG)
    save_parameters(params,folder/'preprocessing.json')
    x,y = _supervised_arrays(train_raw,params); vx,vy = _supervised_arrays(val_raw,params)
    if int(y.max()) >= NCLASS or int(vy.max()) >= NCLASS: raise ValueError('Invalid MLP labels')
    pure.set_seed(SEED); model = NodeMLP(**MLP_CFG); opt = torch.optim.Adam(model.parameters(),lr=LR)
    best = float('inf'); stale = 0; history = []
    for epoch in range(1,401):
        model.train(); opt.zero_grad(set_to_none=True); loss = F.cross_entropy(model(x),y); loss.backward(); opt.step()
        tl,ta = _measure(model,x,y); vl,va = _measure(model,vx,vy)
        improved = vl < best
        if improved:
            best = vl; stale = 0; save_checkpoint(path,model,MLP_CFG,epoch,'validation_loss',vl)
        else: stale += 1
        history.append({'epoch':epoch,'train_loss':tl,'train_accuracy':ta,'validation_loss':vl,
                        'validation_accuracy':va,'is_best':improved})
        if stale >= 30: break
    write_csv(folder/'training_history.csv',history)
    write_json(folder/'complete.json',{'best_epoch':torch.load(path,weights_only=True)['selected_epoch'],
               'epochs_run':len(history),'selection':'lowest validation loss','max_epochs':400,'patience':30,
               'preprocessing_fit_nodes':params['fit_row_count']})
    return restore(path,NodeMLP,MLP_CFG)


def train_graph_model(folder, kind, train, val):
    folder.mkdir(parents=True, exist_ok=True)
    cls, config, epochs, forward = {
        'pure_gnn':(PureGNN,GNN_CFG,200,gnn_forward),
        'gnn_mlp':(GNNMLP,GNN_CFG,200,gnn_forward),
        'correction':(GNNCorrection,CORR_CFG,200,correction_forward),
        'joint':(MLPGNN,GNN_CFG,100,gnn_forward),
    }[kind]
    path = folder/'best_model.pt'
    if (folder/'complete.json').exists(): return restore(path,cls,config)
    pure.set_seed(SEED); model = cls(**config); opt = torch.optim.Adam(model.parameters(),lr=LR)
    generator = torch.Generator(device='cpu').manual_seed(SEED)
    total = sum(int(g.label_mask_l1.sum()) for g in train)
    best = -float('inf') if kind == 'joint' else float('inf'); history = []; best_epoch = 0
    for epoch in range(1,epochs+1):
        if kind in ('pure_gnn', 'gnn_mlp'): tr = pure.train_epoch(model,opt,train,torch.device('cpu'),generator)
        elif kind == 'correction': tr = correction._train_epoch(model,opt,train,total,generator)
        else: tr = joint._train_epoch(model,opt,train,total,generator)
        va = metrics(model,val,forward)
        value = va['macro_f1'] if kind == 'joint' else va['loss']
        improved = value > best if kind == 'joint' else value < best
        if improved:
            best = value; best_epoch = epoch
            save_checkpoint(path,model,config,epoch,'validation_macro_f1' if kind=='joint' else 'validation_loss',value)
        history.append({'epoch':epoch,'train_loss':tr['loss'],'train_accuracy':tr['accuracy'],
                        'validation_loss':va['loss'],'validation_accuracy':va['accuracy'],
                        'validation_macro_f1':va['macro_f1'],'validation_weighted_f1':va['weighted_f1'],
                        'is_best':improved})
        if epoch % 25 == 0: print(f'{kind}: {epoch}/{epochs}, best epoch {best_epoch}',flush=True)
    write_csv(folder/'training_history.csv',history)
    write_json(folder/'complete.json',{'best_epoch':best_epoch,'epochs_run':epochs,
               'selection':'highest validation macro F1' if kind=='joint' else 'lowest validation loss'})
    return restore(path,cls,config)


def logits_for(model, graph, params):
    x = torch.from_numpy(transform(graph.x,params)); model.eval()
    with torch.no_grad(): return model(x).detach().cpu()


def save_logits(folder, graphs, model, params, split, fold_by_id=None):
    folder.mkdir(parents=True,exist_ok=True); records = {}
    for g in graphs:
        logits = logits_for(model,g,params).numpy().astype(np.float32,copy=False)
        if logits.shape != (len(g.field_names),NCLASS) or not np.isfinite(logits).all():
            raise ValueError('Invalid generated logits')
        filename = 'graph_'+hashlib.sha256(g.dataset_id.encode()).hexdigest()[:24]+'.npz'
        np.savez_compressed(folder/filename, dataset_id=np.array(g.dataset_id), logits=logits,
                            field_names=np.array(g.field_names), split=np.array(split),
                            fold_id=np.array(fold_by_id[g.dataset_id] if fold_by_id else -1))
        records[g.dataset_id] = filename
    write_json(folder/'index.json',records)
    return records


def load_logits(graphs, folder, split, fold_by_id=None):
    index = json.loads((folder/'index.json').read_text(encoding='utf-8')); result = []
    for g in graphs:
        with np.load(folder/index[g.dataset_id],allow_pickle=False) as z:
            a = z['logits'].copy()
            if str(z['dataset_id'].item()) != g.dataset_id or tuple(z['field_names'].tolist()) != g.field_names:
                raise ValueError('Logit identity/order mismatch')
            if str(z['split'].item()) != split or a.shape != (len(g.field_names),NCLASS) or not np.isfinite(a).all():
                raise ValueError('Logit split/shape mismatch')
            if fold_by_id and int(z['fold_id'].item()) != fold_by_id[g.dataset_id]: raise ValueError('Fold mismatch')
        result.append(correction.CorrectionGraph(g.dataset_id,split,torch.from_numpy(a),g.edge_index,
                      g.edge_attr,g.y_l1,g.label_mask_l1,g.field_names))
    return result


def ensure_fold_coverage(folds, train_raw):
    """Repair GroupKFold only when a fit fold would lose a training class."""
    graphs = {g.dataset_id:g for g in train_raw}
    members, assigned = {}, {}
    for r in folds:
        gid = r['group_id']; members.setdefault(gid,[]).append(r['dataset_id'])
        if gid in assigned and assigned[gid] != int(r['fold_id']): raise ValueError('GroupKFold split a group')
        assigned[gid] = int(r['fold_id'])
    vectors = {gid:sum((torch.bincount(graphs[i].y_l1[graphs[i].label_mask_l1],minlength=NCLASS)
                        for i in ids),torch.zeros(NCLASS,dtype=torch.long)).numpy()
               for gid,ids in members.items()}
    total = sum(vectors.values(),np.zeros(NCLASS,dtype=np.int64))
    def quality(a):
        held = np.zeros((3,NCLASS),dtype=np.int64); sizes = np.zeros(3,dtype=np.int64)
        for gid,fold in a.items(): held[fold] += vectors[gid]; sizes[fold] += len(members[gid])
        missing = int(np.sum((total[None,:]-held)==0))
        return (missing, int(np.max(sizes)-np.min(sizes)), int(np.sum((sizes-52)**2)))
    initial = quality(assigned); current = initial
    while current[0]:
        best, best_score = None, current
        gids = sorted(assigned)
        for pos,a in enumerate(gids):
            for b in gids[pos+1:]:
                if assigned[a] == assigned[b]: continue
                candidate = {**assigned,a:assigned[b],b:assigned[a]}
                score = quality(candidate)
                if score < best_score: best, best_score = candidate, score
        if best is None or best_score[0] >= current[0]: break
        assigned, current = best, best_score
    return [{**r,'fold_id':assigned[r['group_id']]} for r in folds], {'before':initial[0],'after':current[0]}


def run(run_dir, reuse_stages_from=None):
    torch.set_num_threads(1); pure.set_seed(SEED)
    manifest = SPLIT_DIR/'graph_split_manifest.csv'; group_path = SPLIT_DIR/'graph_groups.csv'
    data = load_graph_dataset(GRAPH_DIR,manifest,GRAPH_DIR/'graph_metadata.json')
    if data.l1_code_to_index != {c:i for i,c in enumerate(CODES)}: raise ValueError('Unexpected label mapping')
    splits = {s:data.get_split(s) for s in ('train','validation','test')}
    if [len(splits[s]) for s in splits] != [156,34,34]: raise ValueError('Unexpected fixed split')
    group_rows = {r['dataset_id']:r for r in read_csv(group_path)}
    rows = read_csv(manifest)
    if len(group_rows)!=224 or any(group_rows[r['dataset_id']]['group_id'] != r['group_id'] or
           group_rows[r['dataset_id']]['split'] != r['split'] for r in rows): raise ValueError('Group mapping mismatch')
    group_splits = {}
    for r in rows: group_splits.setdefault(r['group_id'],set()).add(r['split'])
    if any(len(s)>1 for s in group_splits.values()): raise ValueError('Group split leakage')
    fingerprint = {'manifest_sha256':sha(manifest),'groups_sha256':sha(group_path),
                   'metadata_sha256':sha(GRAPH_DIR/'graph_metadata.json'),
                   'runner_sha256':sha(Path(__file__)), 'mapping':data.l1_code_to_index,
                   'seed':SEED,'mlp':MLP_CFG,'gnn':GNN_CFG,'correction':CORR_CFG}
    run_dir.mkdir(parents=True,exist_ok=True); config_path = run_dir/'run_config.json'
    if config_path.exists():
        if json.loads(config_path.read_text(encoding='utf-8')) != fingerprint: raise ValueError('Run input changed')
    else: write_json(config_path,fingerprint)
    if reuse_stages_from:
        source = Path(reuse_stages_from).resolve()
        previous = json.loads((source/'run_config.json').read_text(encoding='utf-8'))
        if not (source/'finished.json').exists() or any(previous.get(k) != v for k,v in fingerprint.items() if k != 'runner_sha256'):
            raise ValueError('Reusable stages do not match the current fixed data/configuration')
        for stage in ('pure_mlp','pure_gnn','joint'):
            dest = run_dir/stage; dest.mkdir(parents=True,exist_ok=True)
            for name in ('best_model.pt','training_history.csv','complete.json','preprocessing.json'):
                if (source/stage/name).exists() and not (dest/name).exists(): shutil.copy2(source/stage/name,dest/name)
        write_json(run_dir/'reused_stages.json',{'source':str(source),'stages':['pure_mlp','pure_gnn','joint'],
                   'reason':'Unchanged 224-graph training; only OOF group coverage repaired. Test metrics not copied.'})
    write_json(run_dir/'label_mapping.json',{'l1_code_to_index':data.l1_code_to_index,
               'l1_index_to_code':{i:c for i,c in enumerate(CODES)},'excluded':['L14']})
    train_raw, val_raw = splits['train'], splits['validation']
    params = fit_parameters([g.x for g in train_raw]); save_parameters(params,run_dir/'preprocessing.json')
    if params['fit_row_count'] != sum(len(g.field_names) for g in train_raw): raise AssertionError('Fit count mismatch')
    train, val = processed(train_raw,params), processed(val_raw,params)
    print('Training Pure MLP',flush=True)
    mlp, _ = train_mlp(run_dir/'pure_mlp',train_raw,val_raw,params)
    print('Training Pure GNN',flush=True)
    gnn, _ = train_graph_model(run_dir/'pure_gnn','pure_gnn',train,val)

    # Reuse the original GroupKFold procedure, with the unified group_id as key.
    train_rows = [{**r,'effective_group_key':r['group_id']} for r in rows if r['split']=='train']
    folds, coverage_repair = ensure_fold_coverage(oof._make_fold_manifest(train_rows),train_raw)
    fold_by_id = {r['dataset_id']:int(r['fold_id']) for r in folds}
    group_folds = {}
    for r in folds: group_folds.setdefault(r['group_id'],set()).add(r['fold_id'])
    if len(fold_by_id)!=156 or any(len(s)>1 for s in group_folds.values()): raise ValueError('OOF group leakage')
    write_csv(run_dir/'oof'/'fold_manifest.csv',folds)
    fold_reports = []; all_oof = run_dir/'oof'/'logits'; all_oof.mkdir(parents=True,exist_ok=True)
    combined_index = {}
    for fold in range(3):
        fit = [g for g in train_raw if fold_by_id[g.dataset_id]!=fold]
        held = [g for g in train_raw if fold_by_id[g.dataset_id]==fold]
        counts = torch.zeros(NCLASS,dtype=torch.long)
        for g in fit: counts += torch.bincount(g.y_l1[g.label_mask_l1],minlength=NCLASS)
        missing = [c for i,c in enumerate(CODES) if counts[i]==0]
        fp = fit_parameters([g.x for g in fit]); folder = run_dir/'oof'/f'fold_{fold}'
        print(f'Training OOF fold {fold}, fit {len(fit)}, held {len(held)}, missing {missing}',flush=True)
        model,_ = train_mlp(folder,fit,val_raw,fp)
        index = save_logits(folder/'held_logits',held,model,fp,'train',fold_by_id)
        # Keep each fold's logits in its own directory; the combined index is verified below.
        for did, filename in index.items(): combined_index[did] = f'../fold_{fold}/held_logits/{filename}'
        fold_reports.append({'fold_id':fold,'fit_graphs':len(fit),'held_graphs':len(held),
                             'fit_missing_classes':missing,'fit_ids':sorted(g.dataset_id for g in fit),
                             'held_ids':sorted(g.dataset_id for g in held),'preprocessing_fit_nodes':fp['fit_row_count']})
    write_json(all_oof/'index.json',combined_index)
    write_json(run_dir/'oof'/'fold_validation.json',{'cross_fold_group_count':0,'coverage_repair':coverage_repair,'folds':fold_reports})
    train_corr = load_logits(train_raw,all_oof,'train',fold_by_id)
    print('Training Final MLP for staged correction',flush=True)
    final_mlp,_ = train_mlp(run_dir/'staged_final_mlp',train_raw,val_raw,params)
    save_logits(run_dir/'staged_logits'/'validation',val_raw,final_mlp,params,'validation')
    val_corr = load_logits(val_raw,run_dir/'staged_logits'/'validation','validation')
    print('Training staged GNN Correction',flush=True)
    corr,_ = train_graph_model(run_dir/'staged_correction','correction',train_corr,val_corr)
    print('Training Joint MLP + GNN',flush=True)
    joint_model,_ = train_graph_model(run_dir/'joint','joint',train,val)

    # All four model checkpoints are selected before the Test labels are evaluated.
    test_raw = splits['test']; test = processed(test_raw,params)
    save_logits(run_dir/'staged_logits'/'test',test_raw,final_mlp,params,'test')
    test_corr = load_logits(test_raw,run_dir/'staged_logits'/'test','test')
    models = [('pure_mlp',mlp,mlp_forward,val,test),('pure_gnn',gnn,gnn_forward,val,test),
              ('staged_correction',corr,correction_forward,val_corr,test_corr),
              ('joint',joint_model,gnn_forward,val,test)]
    summary = []
    for name,model,forward,vg,tg in models:
        folder = run_dir/name
        for split,graphs in (('validation',vg),('test',tg)):
            m = metrics(model,graphs,forward,True)
            write_json(folder/f'{split}_metrics.json',m)
            write_csv(folder/f'{split}_per_class.csv',m['per_class'])
            matrix = [{'true_class':CODES[i],**{c:row[j] for j,c in enumerate(CODES)}}
                      for i,row in enumerate(m['confusion_matrix'])]
            write_csv(folder/f'{split}_confusion_matrix.csv',matrix)
            summary.append({'model':name,'split':split,**{k:m[k] for k in ('loss','accuracy','macro_f1','weighted_f1','supervised_nodes')}})
    write_csv(run_dir/'metrics_summary.csv',summary)
    write_json(run_dir/'finished.json',{'models':[m[0] for m in models],'test_used_for_selection':False,
               'oof_group_leakage':0,'preprocessing_fit_split':'train','num_classes':NCLASS})
    print('Training complete:',run_dir,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--reuse-stages-from',type=Path,help='Reuse unchanged stages from a completed verified-224 run')
    args = parser.parse_args()
    destination = args.run_dir or RUNS/datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%S_%fZ')
    run(destination,args.reuse_stages_from)
