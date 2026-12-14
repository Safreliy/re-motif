"""Explicit architecture counts and per-chain inference storage accounting."""
from collections import defaultdict
import numpy as np


def mosaic(config, classes):
    """One RGB inference. Conv/linear MACs count zero-padded taps, no biases."""
    w, g, l, h = (config[k] for k in ('width','group','levels','pool'))
    if w % g or l < 2:
        raise ValueError('invalid VI dimensions')
    fine = min(l-1, 2)
    area = fine*256+(l-fine)*64
    patch = 12*w
    bank = (3*l*(w//g) if config["inner"]=="untied" else 16)*9*g*g
    mix = l*w*w
    bn = (l+1)*2*w
    head = w*h*h*classes
    calls = area*(w//g)
    inner = {'identity':0, 'silu_p':1, 'silu_q':1}.get(config['inner'],2)*area*w
    shared = patch+bank+mix+bn
    return dict(mac=256*patch+area*(27*g*w+w*w)+head,
                inner_scalars=inner, outer_scalars=(256+area)*w,
                sites=l*(w//g), calls=calls, bank=bank, shared=shared,
                head=head+classes, one_task=shared+head+classes)


def cnn(classes):
    """V controls.cnn. Three 3×3 kernels, stride 1. Maxpool after each."""
    backbone = mac = 0
    side, input_width = 32,3
    for width in (32,64,96):
        weights = 9*input_width*width
        backbone += weights+2*width
        mac += side*side*weights
        side //= 2
        input_width = width
    return dict(mac=mac+384*classes, backbone=backbone, head=385*classes,
                one_task=backbone+385*classes)


def plain(config, classes):
    """Separable controls with 1 or 3 depthwise spatial calls per level."""
    w,l = config['width'],config['levels']
    if config['inner'] not in ('plain','deep') or l<3:
        raise ValueError('invalid separable architecture')
    depth = 1 if config['inner']=='plain' else 3
    area = 512+64*(l-2)
    shared = w*(12+l*(9*depth+w)+2*(l+1))
    head = (4*w+1)*classes
    return dict(mac=256*12*w+area*w*(9*depth+w)+4*w*classes, shared=shared,
                inner_scalars=(depth-1)*area*w, outer_scalars=(256+area)*w,
                head=head, one_task=shared+head)


def chain_cost(rows, sequences, reset=False, external=False):
    """Charge every retained reset checkpoint. Reuse slots across orders only logically.

    For accumulation the complete latest state serves all seen tasks. For reset
    every previously adapted model must remain available. No snapshots used only
    for research or audit are counted as deployment storage.
    """
    def index(r):
        if reset:
            return r['seed'],r['task']
        return r['seed'], r['order'], r['task']
    lookup = {index(r):r for r in rows}
    if len(lookup)!=len(rows) or not rows:
        raise ValueError('duplicate or absent method/seed/order/task')
    counts = defaultdict(list)
    seen = set()
    for seed in sorted({r['seed'] for r in rows}):
        for order,seq in enumerate(sequences):
            if external:
                seq = ['c10all']
            retained = time = 0.
            for pos,task in enumerate(seq,1):
                key = (seed,task) if reset else (seed,order,task)
                if key not in lookup:
                    raise ValueError(f'incomplete chain {key!r}')
                seen.add(key)
                r = lookup[key]
                if not reset and r['pos'] != (9 if external else pos):
                    raise ValueError('bad position')
                if not 0 < r['bytes'] <= 2*1024**2:
                    raise ValueError('state exceeds budget')
                retained = retained+r['bytes'] if reset else r['bytes']
                probe = r['times'][0]
                fit = r['times'][-1]
                if not 0<=probe<=fit or not np.isfinite(fit):
                    raise ValueError('invalid timing')
                time += fit
                counts[pos].append([probe,fit-probe,fit,time,retained,r['bytes'],r['seconds']])
    if seen != set(lookup):
        raise ValueError('unused rows')
    table = []
    fields = ['probe_s','after_s','fit_s','cumulative_s','retained_bytes','state_bytes','wall_s']
    for values in counts.values():
        a = np.array(values)
        table.append(dict(zip(fields, a.mean(0).tolist())))
    return dict(position=table, max_state=max(r['bytes'] for r in rows),
                physical=len(rows), logical=sum(map(len,counts.values())),
                fit_s=float(np.mean([r['fit_s'] for r in table])),
                fit_sd=float(np.std([v[2] for block in counts.values() for v in block])),
                storage=table[-1]['retained_bytes'])


def amortize(adaptation, source_s, n=8):
    """Charge one complete source per independent sequence, including reset."""
    if n<=0 or source_s<0 or not np.isfinite(source_s):
        raise ValueError('invalid pretraining allocation')
    return adaptation['fit_s']+source_s/n
