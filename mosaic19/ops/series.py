"""Reconcile a completed bank manifest against the per-layer and teacher records."""
import argparse,json,math
from pathlib import Path

def audit(root,series):
    def read(key):
        return json.loads((root/(key+'.json')).read_bytes())
    ref={(row['layer'],row['split']):row for row in read('teacher_all')}
    assert len(ref)==120
    table=read(series)
    assert set(map(int,table))==set(range(40))
    manifests=set()
    payload=serialized=0
    changes=[]
    improvements=[]
    sharing=[]
    active=[]
    for i in range(40):
        entry=table[str(i)]
        run=read('bank_'+Path(entry['path']).stem)
        assert run['args']['layer']==i and run['path']==entry['path']
        assert run['sha256']==entry['sha256'] and entry['sha256'] not in manifests
        manifests.add(entry['sha256'])
        assert run['history'][-1][0]==127 and run['delta_gain_l2']>0
        for split in ('train','calibration','dev'):
            assert run['inputs'][split]['sha256']==ref[i,split]['sha256']
        assert sum(run['payload'].values())==entry['payload']<=entry['bytes']==run['bytes']
        payload+=entry['payload']
        serialized+=entry['bytes']
        for name in ('initial','trained','trained_no_sharing'):
            result=run[name]
            sums=[sum(x) for x in zip(*result['docs'].values())]
            assert math.isclose(sums[2]/sums[3],result['moe_nmse'],rel_tol=2e-6)
        assert entry['dev']==run['trained']['moe_nmse']
        changes.append(run['train_seconds'])
        improvements.append(entry['dev']<run['initial']['moe_nmse'])
        sharing.append(entry['dev']<run['trained_no_sharing']['moe_nmse'])
        active.append(sum(all(float(a)!=0 for a in coeff) for coeff in run['coef']))
    source=40*256*3*(2048*512+4*16*4)
    return dict(series=series,layers=len(manifests),source=source,payload=payload,serialized=serialized,
                compression=source/serialized,train_seconds=sum(changes),improved_layers=sum(improvements),
                improved_vs_masked=sum(sharing),experts_two_nonzero=sum(active))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('series')
    p.add_argument('--root',type=Path,default=Path('scratch/mirror'))
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.series),indent=2))
