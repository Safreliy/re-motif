"""Independent audit of the predeclared K176/K192 comparison (board #5017)."""
from argparse import ArgumentParser
import itertools
import json
import math
from pathlib import Path
from statistics import geometric_mean

LAYERS = (0,3,20,37)
CANDIDATES = ((176,131),(192,80))
SOURCE = 256*3*(512*2048+4*16*4)


def require(condition,label):
    if not condition:
        raise ValueError(label)


def check(root,layer):
    records = []
    inputs = None
    for k,q in CANDIDATES:
        file = root/f'bank_L{layer:02}_K{k}_S2_R0_all_q4x{q}.json'
        d = json.loads(file.read_bytes())
        a = d['args']
        require((a['layer'],a['k'],a['s'],a['rank'],a['q4'],a['seed'],a['steps'])==
                (layer,k,2,0,q,1901,128),file)
        if inputs is not None:
            require(inputs==d['inputs'],'unpaired inputs')
        inputs = d['inputs']
        for i,(split,n) in enumerate((('train',8),('calibration',4),('dev',4)),1):
            require(inputs[split]['docs']==[str(i*100000+j) for j in range(n)],split)
            require(inputs[split]['tokens']==256*n,'truncated docs')
        if layer==0:
            pilot = json.loads(Path(__file__).with_name('verified_l00.json').read_bytes())
            require({s:v['sha256'] for s,v in inputs.items()}==pilot['pilot_sha'],'L00 SHA')
        require(d['identity']['expert_nmse']<=.001,'identity')
        payload = 3*512*2048*(3*k+q)//8+3*512*2048*k//64+512*k*4+256*2*12
        require(payload==sum(d['payload'].values())<=d['bytes']<=SOURCE/3,'budget')
        require(len(set(d['centers']))==k and d['trainable']==k*512+512,'bank')
        require(len(d['ids'])==256 and all(len(row)==2 and 0<=min(row)<=max(row)<k for row in d['ids']),'maps')
        docs = d['trained']['docs']
        require(sorted(docs)==['0','1','2','3'],'document keys')
        stats = {key:[v[2],v[3]] for key,v in docs.items()}
        error = ratio(stats,sorted(stats))
        require(math.isclose(error,d['trained']['moe_nmse'],rel_tol=2e-5),'inconsistent dev sums')
        records.append(dict(k=k,sha256=d['sha256'],dev=error,docs=stats,serialized=d['bytes'],
                            ratio=SOURCE/d['bytes'],without_sharing=d['trained_no_sharing']['moe_nmse']))
    # GPU index_add reductions use float32 and may differ by a few ulps.
    drift = max(abs(records[0]['docs'][key][1]/records[1]['docs'][key][1]-1.)
                for key in records[0]['docs'])
    require(drift<=2e-5,'different denominator')
    return dict(layer=layer,inputs=inputs,records=records,max_denominator_rel=drift)


def ratio(stats,draw):
    return sum(stats[key][0] for key in draw)/sum(stats[key][1] for key in draw)


def compare(root,layers):
    rows = [check(root,l) for l in layers]
    result = dict(layers=rows)
    if tuple(layers)==LAYERS:
        scores = [geometric_mean(row['records'][i]['dev'] for row in rows) for i in range(2)]
        result['geometric_mean'] = {k:s for (k,_),s in zip(CANDIDATES,scores)}
        result['argmin'] = CANDIDATES[scores.index(min(scores))][0]
        # Same draw across layers, preserving correlation across the four documents.
        def value(i,draw):
            return geometric_mean(ratio(row['records'][i]['docs'],draw) for row in rows)
        delta = sorted(value(0,draw)-value(1,draw)
                       for draw in itertools.product(('0','1','2','3'),repeat=4))
        result['delta_ci95'] = [delta[6],delta[249]]
    return result


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--layers',nargs='+',type=int,default=LAYERS)
    args = parser.parse_args()
    print(json.dumps(compare(args.root,args.layers),indent=2))
