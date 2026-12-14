"""NumPy FP64 interpreter for offline MVI1 cross-checks. No torch required."""
from base64 import b64decode
from pathlib import Path
import hashlib
import json

import numpy as np

from .codec import decode
from .metrics import routes


def silu(x):
    return x*np.exp(-np.logaddexp(0,-x))


def forward(payload, task, image, disable=None):
    """One normalized C×H×W input, fixed BN, optional local phi bypass by type."""
    cfg,defs = payload['config'],payload['defs']
    s = {k:v.astype('float64',copy=False) for k,v in payload['state'].items()}
    for key,v in payload.get('versions',{}).get(task,{}).get('state',{}).items():
        s[key] = v.astype('float64',copy=False)
    g, w, levels, pool = [cfg[k] for k in ('group','width','levels','pool')]
    skip, gain, inner = [cfg[k] for k in ('skip','gain','inner')]
    ids = np.array(payload['tasks'][task]['map']).reshape(levels,-1)

    def norm(x,key):
        a = s[key+'.weight']/np.sqrt(s[key+'.running_var']+1e-5)
        y = x-s[key+'.running_mean'][:,None,None]
        return y*a[:,None,None]+s[key+'.bias'][:,None,None]

    def phi(x,t):
        if t==disable or inner=='identity' or (inner,defs[t]['kind']) in (('silu_p','Q'),('silu_q','P')):
            return x
        if inner in ('silu','gate','silu_p','silu_q'):
            return silu(x*gain)/gain*(2 if inner=='gate' else 1)
        if inner=='relu':
            return np.maximum(x,0)
        raise ValueError(inner)

    def conv(t,x):
        pad = np.pad(x,((0,0),(1,1),(1,1)))
        patches = np.lib.stride_tricks.sliding_window_view(pad,(3,3),axis=(1,2))
        return np.einsum('oiuv,ixyuv->oxy',s['bank'][t],patches)

    patch = image.reshape(3,16,2,16,2)
    rgb = np.einsum('oiuv,ixuyv->oxy',s['patch.0.weight'],patch)
    x = silu(norm(rgb,'patch.1'))
    layers = []
    for i,row in enumerate(ids):
        if i==min(2,levels-1):
            x = x.reshape(w,8,2,8,2).mean((2,4))
        activations = []
        for q, z in zip(row,np.split(x,w//g)):
            p,c = defs[q]['left'], defs[q]['right']
            a,b = defs[p]['left'], defs[p]['right']
            h = conv(a,z)
            u = phi(h,p)
            r = (skip*z + conv(b,u))/np.sqrt(1+skip**2)
            v = phi(r,q)
            t = (skip*z + conv(c,v))/np.sqrt(1+skip**2)
            activations.append((h,u,r,v,t))
        layer = dict(zip(('a','u','p','v','q'),map(np.concatenate,zip(*activations))))
        layer['x'] = x
        mix = np.einsum('oi,ixy->oxy',s[f'mix.{i}.0.weight'][:,:,0,0],layer['q'])
        x = silu(x+norm(mix,f'mix.{i}.1'))
        layer['out'] = x
        layers.append(layer)
    features = x.reshape(w,pool,8//pool,pool,8//pool).mean((2,4)).ravel()
    scores = s['heads.'+task+'.weight']@features + s['heads.'+task+'.bias']
    return scores, layers


def symmetric_slope(payload, task, image, cls, key, i, eps=1e-5, disable=None):
    """Derivative of the independent interpreter by central differences."""
    state = {**payload['state'],**payload.get('versions',{}).get(task,{}).get('state',{})}
    x = {**payload, 'state':state, 'versions':{}}
    z = image.copy()
    if key=='pixel':
        arr = z
    else:
        arr = state[key] = state[key].astype('float64')
    value = arr.flat[i]
    arr.flat[i] = value+eps
    plus = forward(x,task,z,disable)[0][cls]
    arr.flat[i] = value-eps
    minus = forward(x,task,z,disable)[0][cls]
    return float(plus-minus)/(2*eps)


def verify(job, directory):
    trace, task = job['trace'],job['task']
    blob = (Path(directory)/trace['archive']).read_bytes()
    if hashlib.sha256(blob).hexdigest() != trace['sha256']:
        raise ValueError('wrong archive')
    p = decode(blob)
    if p['tasks'][task]['map']!=job['routes'] or p['defs']!=job['defs']:
        raise ValueError('route mismatch')
    if routes(p['config'],p['defs'],p['tasks'])[task]!=job['usage']:
        raise ValueError('wrong reuse counts')
    focus = trace['focus']
    result = []
    for row in trace['samples']:
        raw = b64decode(row['rgb'], validate=True)
        if hashlib.sha256(raw).hexdigest()!=row['rgb_sha256']:
            raise ValueError('wrong RGB')
        i = row['index']
        if job['ids'][i]!=row['id'] or job['labels'][i]!=row['truth']:
            raise ValueError('wrong example')
        x = (np.frombuffer(raw,'u1').reshape(3,32,32)-127.5)/127.5
        z,_ = forward(p,task,x)
        gap = float(np.abs(z-row['logits']).max())
        for k,ref in row['variants'].items():
            v,_ = forward(p,task,x,disable=focus[k])
            gap = max(gap,float(np.abs(v-ref).max()))
        cls = row['cls']
        idx = focus['kernel']*p['state']['bank'][0].size+row['weight_index']
        weight = symmetric_slope(p,task,x,cls,'bank',idx)
        pixel = symmetric_slope(p,task,x,cls,'pixel',row['pixel'])
        result.append(dict(id=row['id'], cls_match=bool(z.argmax()==cls), max_abs=gap,
                           weight_gap=abs(weight-row['slope']), pixel_gap=abs(pixel-row['rgb_slope'])))
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostics', nargs='+', type=Path)
    args = parser.parse_args()
    for path in args.diagnostics:
        for job in json.loads(path.read_bytes())['jobs']:
            if 'trace' in job:
                print(json.dumps(dict(model=job['path'], task=job['task'], checks=verify(job,path.parent)),
                                 allow_nan=False))


if __name__=='__main__':
    main()
