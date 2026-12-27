"""Compute supplementary C from the archived validation probabilities only."""
from datetime import datetime, timezone
import shutil
import torch
from .soft_voting import ROOT, GROUPS, KEYS, NAMES, read, check, save, plot, v


def main():
    src = ROOT/'soft_voting_runs/20261227T172128_690538Z'
    cfg = read(src/'config.json')
    codes = v.CODES
    check(cfg['split']=='validation' and cfg['mapping']==dict(zip(codes,range(16))), 'mapping')
    joint = cfg['checkpoints']['joint']
    check(joint['epoch']==87 and joint['selection']=='highest validation macro F1', 'joint')
    nodes = v.read_csv(src/'nodes.csv')
    ids = [str(i) for i in range(len(nodes))]
    check([n['row_id'] for n in nodes]==ids and len({(n['dataset_id'],n['node']) for n in nodes})==len(nodes)==467, 'nodes')
    mask = torch.tensor([n['supervised']=='True' for n in nodes])
    y = torch.tensor([codes.index(n['label']) for n in nodes if n['supervised']=='True'])
    check(len(y)==344 and len({n['dataset_id'] for n in nodes})==34, 'validation')
    members = GROUPS['C']
    cache, hashes = [], {}
    for name in members:
        cp = cfg['checkpoints'][name]
        check(name=='joint' or cp['epoch']==cp['min_loss_epoch'], name)
        file = src/name/'probabilities.csv'
        hashes[name] = v.sha(file)
        rows = v.read_csv(file)
        check([r['row_id'] for r in rows]==ids, name)
        p = torch.tensor([[float(r[c]) for c in codes] for r in rows],dtype=torch.float64)
        check((p>=0).all() and (p.sum(1)-1).abs().max()<1e-12, name)
        check([codes[i] for i in p.argmax(1)]==[r['prediction'] for r in rows],name)
        cache.append(p)
    probs = torch.stack(cache).mean(0)
    pred = probs[mask].argmax(1)
    cm = torch.bincount(y*16+pred,minlength=256).reshape(16,16)
    tp = cm.diag().double()
    support = cm.sum(1)
    precision = tp/cm.sum(0).clamp_min(1)
    recall = tp/support.clamp_min(1)
    f1 = 2*tp/(support+cm.sum(0)).clamp_min(1)
    metrics = dict(loss=torch.nn.functional.nll_loss(probs[mask].log(),y).item(),
                   accuracy=float(tp.sum()/len(y)),macro_f1=float(f1.mean()),
                   weighted_f1=float((f1*support).sum()/len(y)),supervised_nodes=len(y),
                   confusion_matrix=cm.tolist(),per_class=[
                   dict(class_id=c,precision=float(precision[i]),recall=float(recall[i]),
                        f1_score=float(f1[i]),support=int(support[i])) for i,c in enumerate(codes)])
    out = src.parent/datetime.now(timezone.utc).strftime('supplement_%Y%m%dT%H%M%S_%fZ')
    out.mkdir()
    print(out)
    note = 'Ensemble C 为补充性对照实验。Joint Training 使用验证集 Macro-F1 最高的第 87 轮权重，其余四个模型使用验证集 Loss 最低的权重。'
    cfg['groups']['C'] = members
    cfg.update(source_run=src.name, joint_macro_f1_allowed=True, supplementary=note,
               weights_C={m:0.2 for m in members}, probability_sha256=hashes, nodes_sha256=v.sha(src/'nodes.csv'))
    v.write_json(out/'config.json',cfg)
    shutil.copyfile(src/'nodes.csv',out/'nodes.csv')
    rows = [dict(model=r['model'],**{k:float(r[k]) for k in KEYS}) for r in v.read_csv(src/'comparison.csv')]
    check([r['model'] for r in rows]==members+['Ensemble A','Ensemble B'],'order')
    rows.append(save(out,'Ensemble C',probs,metrics))
    v.write_csv(out/'comparison.csv',rows)
    plot(out,rows)
    report = ['# verified-224 验证集结果','',note,'',
              '直接复用五份已保存概率，各占 20%。共 34 张图、467 个节点，其中 344 个监督节点参与评价。Loss 为真实类别平均负对数概率。','',
              '| 模型 | Loss | Accuracy | Macro-F1 | Weighted-F1 |','|---|---:|---:|---:|---:|']
    for name,r in zip(NAMES,rows):
        report.append('| '+name+' | '+format(r['loss'],'.6f')+' | '+' | '.join(format(r[k],'.2%') for k in KEYS[1:])+' |')
    report.extend(['','![八组验证结果](comparison.png)'])
    (out/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(rows[-1], int(tp.sum()))


if __name__ == '__main__':
    main()
