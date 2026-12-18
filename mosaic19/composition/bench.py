"""Pilot CUDA benchmark on one routed MoE, excluding routing logits and residual."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from .core import dispatch, forward, evaluate, reduce


def relative(x, ref):
    return (x-ref).norm().item()/max(1e-20,ref.norm().item())


def timing(fn, reps):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    samples = []
    for _ in range(reps):
        t = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter_ns()-t)*1e-6)
    peak = torch.cuda.max_memory_allocated()
    return dict(ms=statistics.median(samples), samples_ms=samples,
                peak=peak, delta=peak-base, reserved=torch.cuda.max_memory_reserved())


def measure(x, route, p, ids, coef, w, mode, grouped, reps):
    k,m,h = w[0].shape
    def plan():
        return dispatch(route,p,ids,coef,k,mode,grouped)
    full = timing(lambda: forward(x,w,plan()), reps)
    routing = timing(plan,reps)
    tok,a,groups = plan()
    gather = timing(lambda: x.index_select(0,tok),reps)
    y = evaluate(x.index_select(0,tok),w,groups)
    scatter = timing(lambda: reduce(y,tok,a,len(x)),reps)
    calls = torch.bincount(tok,minlength=len(x))
    row = dict(mode=mode,n=len(x),backend='grouped' if grouped else 'loop',
               calls=len(tok)/len(x),hist=torch.bincount(calls).tolist(),
               projection_flops=len(tok)*6*h*m, full=full,
               schedule_ms=routing['ms'], gather_ms=gather['ms'], scatter_ms=scatter['ms'])
    return reduce(y,tok,a,len(x)),row


def sha(path):
    with open(path,'rb') as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
        return digest.hexdigest()


def graph(route,p,ids,coef):
    edges = ids[route]
    counts = [
        r.flatten().unique().numel() for r in edges.cpu()]
    t = counts.index(min(counts))
    return dict(row=t,experts=route[t].tolist(),p=p[t].tolist(),
                bank=edges[t].tolist(),coef=coef[route[t]].tolist())


def run(x,r,p,ref,w,ids,c,b,grouped,reps):
    rows = []
    for n in (1,min(128,len(x))):
        outputs = []
        for mode in ('teacher','naive','union'):
            y,row = measure(x[:n],r[:n],p[:n],ids,c,w if mode=='teacher' else b,
                            mode,grouped,reps)
            row['vs_capture'] = relative(y,ref[:n])
            if outputs:
                row['vs_teacher'] = relative(y,outputs[0])
            if mode=='union':
                row['vs_naive'] = relative(y,outputs[1])
                row['max_abs'] = (y-outputs[1]).abs().max().item()
            outputs.append(y)
            rows.append(row)
    return rows


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


@torch.inference_mode()
def main():
    from mosaic19.model19 import load_experts
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--reps',type=int,default=11)
    parser.add_argument('--maps',nargs='*')
    parser.add_argument('--overlay',type=Path)
    args = parser.parse_args()
    if args.overlay:
        assert args.maps and len(args.maps)==1
    layer = f'L{args.layer:02d}'
    dev = Path(f'data/{layer}_dev.pt')
    data = load(dev)
    assert data['layer']==args.layer
    x,r,p,y = (data[key][:128].cuda() for key in ('x','ids','p','y'))
    ref = (y.float()*p[...,None]).sum(1)
    w = load_experts('model',args.layer,device='cuda')
    paths = [Path(q) for q in args.maps] if args.maps else [
        q for root in ('geometry','bank')
        for q in sorted(Path('runs',root).glob(layer+'_K064_S*.pt'))
        if root=='geometry' or q.stem.endswith('_R0')]
    if not paths:
        # Real weights, fixed untrained map as dispatch control.
        paths = [None]
    data_sha = sha(dev)
    for path in paths:
        if path:
            obj = load(path)
            assert obj.get('left') is None
            ids,c = obj['ids'].cuda().long(),obj['coef'].cuda().float()
            if 'gate' in obj:
                b = tuple(obj[key].cuda().contiguous() for key in ('gate','up','down'))
            else:
                b = tuple(v[obj['centers'].cuda()] for v in w)
            name = path.parent.name+'_'+path.stem
            if args.overlay:
                assert args.overlay.stem.startswith(name+'_p')
                patch = load(args.overlay)
                ids,c = patch['ids'].cuda(),patch['coef'].cuda()
                name = args.overlay.stem
        else:
            ids = torch.arange(len(w[0]),device='cuda')[:,None]%64
            c = torch.ones_like(ids,dtype=torch.float)
            b = tuple(v[:64] for v in w)
            name = layer+'_mod64'
        assert all(q.dtype==x.dtype==torch.bfloat16 and q.shape[1:]==v.shape[1:]
                   for q,v in zip(b,w))
        assert ids.min()>=0 and ids.max()<len(b[0]) and torch.isfinite(c).all()
        result = dict(name=name,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                      dev_sha=data_sha,map_sha=sha(path) if path else None,
                      overlay_sha=sha(args.overlay) if args.overlay else None,
                      graph=graph(r,p,ids,c),k=len(b[0]),s=ids.size(1),
                      rows=run(x,r,p,ref,w,ids,c,b,False,args.reps))
        if hasattr(torch,'_grouped_mm'):
            try:
                rows = run(x,r,p,ref,w,ids,c,b,True,args.reps)
                result['rows'].extend(rows)
            except (RuntimeError,TypeError) as err:
                result['grouped_error'] = str(err)[:300]
        dst = Path('summaries',f'C_{name}.json')
        dst.parent.mkdir(exist_ok=True)
        dst.with_suffix('.tmp').write_text(json.dumps(result,allow_nan=False),encoding='utf8')
        dst.with_suffix('.tmp').replace(dst)
        print(dst,flush=True)
        del b


if __name__=='__main__':
    main()
