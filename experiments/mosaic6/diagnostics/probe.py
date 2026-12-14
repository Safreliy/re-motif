"""Post-training probes. No updates, random draws, or fitting on the query set."""
import json
from contextlib import contextmanager
import numpy as np
import torch
from .metrics import outcomes, routes


@contextmanager
def frozen(model):
    state = [(layer, layer.training) for layer in model.modules()]
    trace, intervene = model.trace, model.intervene
    try:
        model.eval()
        model.trace = None
        model.intervene = {}
        yield
    finally:
        model.trace, model.intervene = trace, intervene
        for layer, training in state:
            layer.training = training


def stats(x):
    # Every channel is a distinct node (level, slot, internal channel).
    a = x.astype(np.float64, copy=False)
    sigma = a.std((0, 2, 3))
    between = a.var(0).mean((1, 2))**.5
    return dict(n=a.size, channels=len(sigma), mean=float(a.mean()), std=float(a.std()),
                negative=float((a < 0).mean()), quantiles=np.quantile(a, [.01,.1,.5,.9,.99]).tolist(),
                constant=int((sigma <= 1e-4).sum()), insensitive=int((between <= 1e-4).sum()))


def norms(a):
    return a.double().flatten(1).norm(dim=1)


def difference(a, b):
    return norms(a-b)/(norms(a)+norms(b)+1e-12)


def probe_one(m, t, x, expected):
    """Two real inputs per sampled reference, with fixed v in both VJPs."""
    with torch.enable_grad():
        pair = x.detach().clone().requires_grad_(True)
        z = m.component(t, pair)
        # Deterministic dense pattern. Never consume the trainer's RNG.
        pos = torch.arange(z[0].numel(), device=z.device).view_as(z[0])
        v = ((pos*31+7).remainder(71) < 35).to(z.dtype)*2-1
        g = torch.autograd.grad(z, pair, v.expand_as(z))[0]
    fx, fy = z.detach().chunk(2)
    gx, gy = g.chunk(2)
    fs, f0 = m.component(t, torch.cat([x.sum(0, keepdim=True), x[:1]*0])).chunk(2)
    total = norms(fx-f0)+norms(fy-f0)
    bias_corrected = norms(fs-fx-fy+f0)/(total+1e-12)
    return torch.stack((bias_corrected[0], difference(gx, gy)[0],
                        (z.detach()-expected).abs().max(), total[0],
                        norms(gx)[0]+norms(gy)[0], norms(f0)[0]))


def probe(m, events, full):
    records, scores, used, acts = [], [], set(), []
    for ev in events:
        level = ev['level']
        ids = torch.as_tensor(ev['ids']).tolist()
        for key, data in zip(('a','p','q'), ids):
            mat = ev[key]
            acts.append(dict(level=level, port=key, side=mat.size(2),
                             **stats(mat.float().cpu().numpy())))
            if key in ('a','p'):
                port,kind = ('u','P') if key=='a' else ('v','Q')
                post = m._phi(mat,kind) if m.inner in ('silu_p','silu_q') else m._phi(mat)
                acts.append(dict(level=level, port=port, side=post.size(2),
                                 **stats(post.float().cpu().numpy())))
            if key == 'a':
                continue
            for slot, t in enumerate(data):
                if not full and t in used:
                    continue
                used.add(t)
                s = slice(slot*m.group, (slot+1)*m.group)
                # Pair first and last to span classes even for sorted query sets.
                inputs = ev['x'][[0,-1], s].contiguous()
                outputs = mat[[0,-1], s]
                scores.append(probe_one(m, t, inputs, outputs))
                records.append(dict(level=level, slot=slot, type=t, port=key))
    if not scores:
        raise ValueError("model emitted no nested call events")
    for r, values in zip(records, torch.stack(scores).tolist()):
        r.update(zip(('affine','jacobian','max_gap','norm','vjp_norm','bias_norm'), values))
    return records, acts


def interventions(m, x, y, task_id, logits, refs):
    """Use matching no-op baselines for grouped and recursive execution."""
    base = logits.cpu().numpy()
    labels = y.cpu().numpy()
    m.intervene = {-1: 'noop'}
    null = m(x, task_id).cpu().numpy()
    check = dict(max_abs=float(np.abs(base-null).max()), **outcomes(base, null, labels))
    # A fallback to the recursive interpreter occurs for changes in depth.
    fast = hasattr(m, '_edited')
    if fast:
        m.intervene = {0: 'noop'}
        grouped = m(x, task_id).cpu().numpy()
        check['grouped_max_abs'] = float(np.abs(base-grouped).max())
    out = []
    for t in sorted(map(int, refs)):
        d = m.defs[t]
        if d['kind'] not in ('P', 'Q'):
            continue
        for op in ('identity', 'ancestor', 'zero'):
            m.intervene = {t: op}
            changed = m(x, task_id).cpu().numpy()
            recursive = not fast or (op == 'ancestor' and 'parent' not in d)
            control = null if recursive else grouped
            out.append(dict(recursive=recursive, type=t, kind=d['kind'], born=d['born'], operation=op,
                            ancestor=d.get('parent',d['left']), **outcomes(control, changed, labels)))
    m.intervene = {}
    return check, out


@torch.inference_mode(False)
@torch.no_grad()
def run(m, x, y, task_id, full=False):
    if x.ndim != 4 or x.shape[1:] != (3,32,32) or len(x) < 2 or y.shape != (len(x),):
        raise ValueError("need RGB [N,3,32,32] and local labels [N], N>=2")
    x, y = x.detach().clone(), y.detach().clone()
    with frozen(m):
        events = []
        m.trace = events.append
        logits = m(x, task_id)
        m.trace = None
        if len(events) != m.levels:
            raise ValueError("missing layer traces")
        calls, acts = probe(m, events, full)
        usage = routes(m.config, m.defs, {str(task_id): m.tasks[str(task_id)]})[str(task_id)]
        result = dict(version=2, task=str(task_id), full=full, config=m.config,
                      seed=m.seed, defs=m.defs, routes=m.tasks[str(task_id)]['map'],
                      usage=usage, calls=calls, activations=acts,
                      logits=logits.tolist(), labels=y.tolist())
        if full:
            result['interpreter'], result['effects'] = interventions(
                m, x, y, task_id, logits, usage['by_id'])
        json.dumps(result, allow_nan=False)
        return result
