"""Independent CPU replay of B checkpoint and C slot aggregation on dev."""
import argparse
import json
from pathlib import Path
import torch
from .audit import Raw, check, digest, rel, rounded


def component(b,name,i):
    if 'gain' not in b:
        return b[name][i].float()
    # q4 uses two nibbles per byte. q3 stores three bit planes, 8 lanes per byte.
    hi = len(b.get(name+'_q4',[]))
    bits, idx = (4,i) if i<hi else (3,i-hi)
    packed = b[f'{name}_q{bits}'][idx]
    scale = b[f'{name}_s{bits}'][idx]
    if bits==4:
        code = torch.cat([packed%16,packed//16],-1)
    else:
        a,c,d = packed.split(16,-1)
        code = torch.cat([((a>>j)&1)+2*((c>>j)&1)+4*((d>>j)&1) for j in range(8)],-1)
    return rounded((code.float()-(2**(bits-1)-.5))*scale.float()).flatten(-2)


def replay(b, a):
    x, ids, p, y = (a[k] for k in ('x','ids','p','y'))
    x = x.float()
    pred = torch.zeros_like(y,dtype=torch.float32)
    union = torch.zeros_like(x)
    k = len(b['gain'] if 'gain' in b else b['gate'])
    route = b['ids'][ids]
    coef = b['coef'][ids]
    used = torch.zeros(len(x),dtype=torch.long)
    for i in range(k):
        tok,slot,j = torch.where(route==i)
        if not len(tok):
            continue
        uniq, inv = tok.unique(return_inverse=True)
        used[uniq] += 1
        g,u,d = [component(b,key,i) for key in ('gate','up','down')]
        v = rounded(x[uniq]@g.T)
        h = rounded(rounded(v.sigmoid()*v)*rounded(x[uniq]@u.T))
        if 'gain' in b:
            h = rounded(h*b['gain'][i])
        z = rounded(h@d.T)
        c = coef[tok,slot,j]
        pred.index_put_((tok,slot),z[inv]*c[:,None],accumulate=True)
        alpha = torch.zeros(len(uniq)).index_add_(0,inv,p[tok,slot]*c)
        union[uniq] += alpha[:,None]*z
    if 'left' in b:
        for i in ids.unique():
            t,s = torch.where(ids==i)
            l,r = b['left'][i].float(),b['right'][i].float()
            h = rounded(rounded(x[t]@l.T)@r.T)
            pred[t,s] += h
            union[t] += h*p[t,s,None]
    mix = (pred*p[:,:,None]).sum(1)
    target = (y.float()*p[:,:,None]).sum(1)
    return dict(expert_nmse=rel(pred,y.float())**2,moe_nmse=rel(mix,target)**2,
                union_rel=rel(union,mix),mean_unique=float(used.float().mean()),
                mean_unique_128=float(used[:128].float().mean()),n=len(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('report',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    info = json.loads(args.report.read_bytes())
    cfg = info['args']
    path = Path(info['path'])
    check(path.parent==Path('runs/bank') and digest(path)==info['sha256'],'checkpoint SHA')
    check(path.stat().st_size==info['bytes'],'serialized size')
    b = torch.load(path,weights_only=True,map_location='cpu')
    payload = {k:v.untyped_storage().nbytes() for k,v in b.items()}
    check(payload==info['payload'],'tensor storage')
    check(torch.equal(torch.tensor(info['ids']),b['ids']) and
          torch.equal(torch.tensor(info['coef']),b['coef']),'checkpoint mapping')
    check(len(set(info['centers']))==cfg['k']==len(b['gain'] if 'gain' in b else b['gate']),'centers')
    check(0<=int(b['ids'].min()) and int(b['ids'].max())<cfg['k'],'id range')
    trainable = sum(v.numel() for k,v in b.items() if k!='ids')
    if 'gain' in b:
        trainable = b['gain'].numel()+b['coef'].numel()
    check(trainable==info['trainable'],'parameters')
    check(set(info['inputs'])=={'train','calibration','dev'},'unexpected split')
    seen = set()
    root = Path(cfg.get('data','data'))
    layer = cfg['layer']
    for split,record in info['inputs'].items():
        check(seen.isdisjoint(record['docs']),'overlap')
        seen.update(record['docs'])
        file = root/f'L{layer:02}_{split}.pt'
        check(digest(file)==record['sha256'],file)
    dev = torch.load(root/f'L{layer:02}_dev.pt',weights_only=True,map_location='cpu')
    n = info['inputs']['dev']['tokens']
    stats = replay(b,{k:dev[k][:n] for k in ('x','ids','p','y')})
    for key in ('expert_nmse','moe_nmse'):
        stats[key+'_abs_delta'] = abs(stats[key]-info['trained'][key])
    raw = Raw(Path('model'))
    change = []
    for j,e in enumerate(info['centers'] if 'gain' not in b else []):
        key = f'model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.weight'
        diff = raw.projection(key,512,2048)-b['gate'][j].float()
        change.append(float(diff.square().sum(dtype=torch.float64)))
    stats.update(sha256=info['sha256'],payload_bytes=sum(payload.values()),trainable=trainable,
                 changed_vs_source=sum(v>0 for v in change),gate_l2_vs_source=sum(change)**.5,
                 gate_l2_vs_init_logged=info['delta_gate_l2'],steps_logged=info['history'][-1][0]+1,
                 compression=(256*3*(512*2048+4*16*4))/sum(payload.values()))
    if 'gain' in b:
        for key in ('changed_vs_source','gate_l2_vs_source','gate_l2_vs_init_logged'):
            stats.pop(key)
        stats.update(gain_l2_vs_ones=float((b['gain'].double()-1).norm()),
                     gain_l2_vs_init_logged=info['delta_gain_l2'])
    print(stats)
    Path('summaries', 'audit_'+args.report.name).write_text(json.dumps(stats,allow_nan=False))


if __name__=='__main__':
    main()
