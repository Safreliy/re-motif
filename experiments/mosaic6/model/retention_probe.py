"""Copy to runner directory W and run: python retention_probe.py d02.plan"""
import json
from pathlib import Path
import sys
from trainer import query,score,model,torch,environment,digest,save
from model.retention import capture,substitute


def load(row):
    path = Path(row['name']+'.pt')
    assert digest(path)==row['pt_sha']
    return model.restore(torch.load(path,map_location='cpu',weights_only=True)['model']).eval()


@torch.no_grad()
def evaluate(row):
    assert row['phase']=='hold' and row['task'] in ('c10','c11')
    prev = json.loads(Path(row['parent']+'.json').read_bytes())
    assert prev['pt_sha']==row['parent_sha'] and prev['phase']=='hold'
    t = prev['task']
    assert t in ('c10','c11') and prev['pos']==1 and t!=row['task']
    former = load(prev)
    current = load(row).cuda()
    x,y,_ = query(t,'hold')
    base = score(current,t,x,y)[1]
    assert abs(base-row['matrix'][t])<1e-6
    results = {k:row[k] for k in ('name','inner','seed','order','recipe','k','parent')}
    results.update(task=t,original=prev['matrix'][t],current=base)
    for mode in ('bn','norm','bank','filters'):
        state = capture(former,mode)
        with substitute(current,dict(mode=mode,state=state)):
            results[mode] = score(current,t,x,y)[1]
        results[mode+'_bytes'] = sum(v.numel()*v.element_size() for v in state.values())
    assert abs(score(current,t,x,y)[1]-base)<1e-6
    return results


if __name__=='__main__':
    plan = Path(sys.argv[1])
    environment(plan)
    source = Path(json.loads(plan.read_bytes())['plan'])
    results = []
    for p in sorted(source.glob('*.json')):
        row = json.loads(p.read_bytes())
        if row.get('mode')=='cum' and row.get('pos')==2:
            results.append(evaluate(row))
    assert results
    save(plan.with_suffix('.json'),results)
    for recipe in sorted(set(r['recipe'] for r in results)):
        group = [r for r in results if r['recipe']==recipe]
        print(recipe,len(group),{k:round(sum(r[k] for r in group)/len(group),4)
              for k in ('original','current','bn','norm','bank','filters')})
