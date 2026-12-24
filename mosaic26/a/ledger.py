"""Reconstruct selected and rejected recipe IDs and observed cal exposure."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def audit(path,frozen,checkpoint=None):
    records = list(map(json.loads,path.read_text().splitlines()))
    header = records[0]
    cfg = header['config']
    assert cfg['halves'] and cfg['kind'] in ('full','spec')
    assert all(header[k]==frozen[k] for k in ('train_sha','cal_sha'))
    assert all(frozen['code'][k]==v for k,v in header['code'].items())
    for module in ('policy','halves'):
        assert header['code'][f'mosaic26.a.{module}']==sha(Path(__file__).with_name(module+'.py'))
    count = cfg['layers']
    total = int(header['args']['steps'])
    assert total>=6
    stages = [total*j//6 for j in range(1,5)]
    edits,cal = [],[]
    for row in records[1:]:
        if 'restart' in row:
            edits = [e for e in edits if e['step']<=row['restart']]
            cal = [e for e in cal if e['step']<=row['restart']]
        if 'edit' in row:
            edits.append(row['edit'])
        if 'step' in row:
            cal.append(row)
    assert cal[-1]['step']==total and records[-1]['unique']==header['params']
    assert [(e['step'],e['layer']) for e in edits]==[(s,i) for s in stages for i in range(count)]
    chosen = [dict() for _ in range(count)]
    stages_detail = []
    for e in edits:
        layer = e['layer']
        active = chosen[layer]
        scores = e['scores']
        assert len(scores)==48 and all(math.isfinite(v) and v>=0 for v in scores)
        assert e['target']==3*(stages.index(e['step'])+1)
        order = sorted((i for i in range(48) if i not in active and scores[i]>0),
                       key=lambda i:(-scores[i],i))
        cut = e['target']-len(active)
        assert e['added']==order[:cut]
        for edge in e['added']:
            active[edge]=e['step']
        assert e['active']==sorted(active)
        stages_detail.append(dict(layer=layer,step=e['step'],accept=e['added'],
            rejected_positive=order[cut:],zero=[i for i in range(48) if i not in active and scores[i]==0]))
    rows = []
    final = cal[-1]
    n = len(final['docs'])*4096
    assert len(final['docs'])==int(header['args']['docs'])
    state = None
    if checkpoint:
        import torch
        torch.set_num_threads(2)
        assert sha(checkpoint)==records[-1]['sha256']
        state = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)['model']
    for i,layer in enumerate(chosen):
        hits = [round(v*n*2) for v in final['load'][i]]
        assert sum(hits)==n*2 and all(0<=v<=n for v in hits)
        if state is not None:
            prefix = f'blocks.{i}.ff.spec.'
            mask = state[prefix+'mask'].flatten()
            delta = state[prefix+'delta'].flatten()
            assert sorted(layer)==mask.nonzero().flatten().tolist()
            assert delta.isfinite().all() and not delta[~mask].count_nonzero()
        for edge,step in sorted(layer.items()):
            consumer,group = divmod(edge,12)
            branch = (group-8 if cfg['kind']=='full' and 8<=group<8+cfg['depth'] else None)
            row = dict(layer=i,consumer=consumer,group=group,tree_node=branch,
                       step=step,cal_tokens=hits[consumer])
            if state is not None:
                row['contrast']=float(delta[edge])
            rows.append(row)
    total_hits = sum(r['cal_tokens'] for r in rows)
    return dict(config=cfg,seed=int(header['args']['seed']),steps=total,log_sha=sha(path),
                checkpoint_sha=records[-1]['sha256'],checked_weights=state is not None,
                cal_bytes=n,selected=len(rows),unseen=sum(not r['cal_tokens'] for r in rows),
                tree_selected=sum(r['tree_node'] is not None for r in rows),
                distinct_consumers=len({(r['layer'],r['consumer']) for r in rows}),
                active_contrasts_per_byte=total_hits/n,edges=rows,events=stages_detail)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('log',type=Path)
    ap.add_argument('frozen',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--checkpoint',type=Path)
    args = ap.parse_args()
    result = audit(args.log,json.loads(args.frozen.read_text()),args.checkpoint)
    args.output.write_text(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
    print({k:v for k,v in result.items() if k not in ('edges','events')})
