"""Q8. One GPU worker, flat script directory, pinned fit and open select only."""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback

if __name__ == '__main__':
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(Path(__file__).resolve().parent/'q8-cache')

import torch
import torch.nn.functional as F
import q8
from q8 import BF, require, key

CAP = 196608
CONTROLS = ('bf16', 'base', 'fast_mixed', 'mixed')
DIRECT = len(q8.MODES)


def stamp(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encode(value):
    return json.dumps(json.loads(json.dumps(value)), sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def positions(cfg, data):
    x, y, doc = data
    full = (y[:, -1] != -100)
    inner = (full & (doc % 11 == 7)).nonzero().flatten().tolist()[:16]
    train = (full & (doc % 11 != 7)).nonzero().flatten().tolist()
    rng = random.Random(cfg['seed'])
    rng.shuffle(train)
    n = cfg['batch'] * cfg['steps']
    require(len(inner) == 16 and len(train) >= n+2, 'fit exhausted')
    return dict(inner=inner, calibration=train[:2],
                train=[(j, rng.randint(0, 512-cfg['length'])) for j in train[2:n+2]])


@torch.no_grad()
def calibrate(m, x, layers):
    captures = {}

    def hook(i):
        def call(a, g, u, d):
            captures[i] = a.flatten(0, 1)
            return q8.mlp(a, g, u, d)
        return call

    m.forward(m.head[x.to(m.device)], 0, {i: hook(i) for i in layers})
    return captures


class Affine(torch.nn.Module):
    def __init__(self, q):
        super().__init__()
        self.q = q
        self.da = torch.nn.Parameter(torch.zeros_like(q.offset, dtype=torch.float32))
        self.db = torch.nn.Parameter(torch.zeros_like(q.scale, dtype=torch.float32))

    def hard(self):
        a, b = self.q.offset.float(), self.q.scale.float()
        return q8.Quant(self.q.code, (a+b*self.da).to(BF), (b*(1+self.db/8)).to(BF))


class Mixed(torch.nn.Module):
    def __init__(self, pairs, trace):
        super().__init__()
        self.pairs, self.trace = pairs, trace
        self.gates = torch.nn.ModuleDict({str(i): Affine(p.gate) for i, p in pairs.items()})
        self.ups = torch.nn.ModuleDict({str(i): Affine(p.up) for i, p in pairs.items()})

    def weights(self, i):
        return self.gates[str(i)].hard().decode(), self.ups[str(i)].hard().decode()

    def write(self, f, i):
        p = self.pairs[i]
        q8.Pair(p.mode, p.mask, self.gates[str(i)].hard(), self.ups[str(i)].hard()).write(f)

    def stats(self):
        return {str(i): dict(mode=p.mode, mask_bytes=p.mask_bytes, extra_bytes=p.extra_bytes,
                             gate_rows=int(p.mask[0].sum()), up_rows=int(p.mask[1].sum()),
                             sse=self.trace.get(i)) for i, p in self.pairs.items()}

    def event(self, step, opt):
        return None


def make_agent(arm, m, data, pos, cfg):
    if arm == 'bf16':
        return None, {}
    cfg = dict(cfg, arm=arm)
    direct = arm not in CONTROLS
    budget = CAP
    if direct:
        import mechanism
        budget = mechanism.budget(cfg)
        require(0 <= budget <= CAP, 'invalid mechanism budget')
    layers = cfg['layers']
    xs = calibrate(m, data[0][pos['calibration']], layers) if arm != 'base' else {}
    weights = {i: m.weights(i) for i in layers}
    pairs, trace = {}, {}
    for i, (g, u, d) in weights.items():
        if arm == 'base':
            pairs[i] = q8.Pair('base', torch.zeros((2, len(g)), dtype=torch.bool, device=m.device),
                               q8.quant(g, 3), q8.quant(u, 4))
        else:
            plan = q8.fit(g, u, d, xs[i], tune=True)
            pairs[i] = plan.allocate(budget, 'mixed', 0 if arm == 'fast_mixed' else 8)
            trace[i] = getattr(plan, 'trace', [])
            del plan
    agent = (mechanism.build(arm, pairs, weights, xs, cfg) if direct else Mixed(pairs, trace))
    return agent, dict(budget=budget, calibration_tokens=1024 if xs else 0, trace=trace)


def mods_for(weights, layers):
    def hook(i):
        def call(x, g, u, d):
            return q8.mlp(x, *weights(i), d)
        return call
    return {i: hook(i) for i in layers}


@torch.no_grad()
def fit_nll(m, data, ids, mods=None):
    x, y = data[:2]
    sums = []
    for b in range(0, len(ids), 4):
        rows = ids[b:b+4]
        z = m.forward(m.head[x[rows].to(m.device)], 0, mods)
        for a, labels in zip(z, y[rows].to(m.device)):
            sums.append(F.cross_entropy(F.linear(a, m.head).float(), labels, reduction='none').double().sum())
    return torch.stack(sums).sum().item() / (512 * len(ids))


def backward(m, x, y, mods, joint):
    # Exact full-vocabulary head gradient in bounded slices.
    with torch.no_grad():
        h = m.head[x]
        if joint:
            teacher = m.forward(h, 0).flatten(0, 1)
    z = m.forward(h, 0, mods).flatten(0, 1)
    grad = torch.empty_like(z)
    losses = []
    for j in range(0, len(z), 256):
        s = slice(j, j+256)
        a = z[s].detach().requires_grad_()
        logits = F.linear(a, m.head).float()
        ce = F.cross_entropy(logits, y.flatten()[s], reduction='sum')
        kd = ce.new_zeros(())
        if joint:
            ref = F.log_softmax(F.linear(teacher[s], m.head).float(), -1)
            kd = F.kl_div(F.log_softmax(logits, -1), ref, reduction='sum', log_target=True)
        loss = ((ce+kd)*.5 if joint else ce) / len(z)
        grad[s], = torch.autograd.grad(loss, a)
        losses.append(torch.stack((loss.detach(), ce.detach()/len(z), kd.detach()/len(z))))
    z.backward(grad)
    return torch.stack(losses).sum(0)


def read_layer(f, mode, shape, i, device):
    if mode == DIRECT:
        import mechanism
        return mechanism.read(f, i, device)
    return q8.Pair.read(f, q8.MODES[mode], *shape, device).weights()


@torch.no_grad()
def snapshot(agent, cfg, device):
    # No teacher stream enters the layer reader. Verify the same hard GPU decode used for training.
    layers, ledger = {}, {}
    for i in cfg['layers'] if agent is not None else ():
        mode = q8.MODES.index(agent.pairs[i].mode) if isinstance(agent, Mixed) else DIRECT
        f = io.BytesIO()
        agent.write(f, i)
        blob = f.getvalue()
        layers[i] = (mode, blob)
        f.seek(0)
        g, u = agent.weights(i)
        rg, ru = read_layer(f, mode, g.shape, i, device)
        require(not f.read(1) and all(t.dtype == BF for t in (g, u, rg, ru))
                and torch.equal(g, rg) and torch.equal(u, ru), f'codec parity layer {i}')
        base = g.numel()*7//8 + g.numel()//64*8
        require(len(blob) <= base + CAP, f'over cap {i}')
        ledger[str(i)] = dict(mode=mode, bytes=len(blob), sha256=digest(blob), base_bytes=base,
                              extra_bytes=len(blob)-base, gate_up_elements=g.numel()*2)
    return layers, ledger, agent.stats() if agent is not None else {}


def pack(m, layers, ledger, f):
    raw = 0
    modes = [layers[i][0] if i in layers else 0 for i in range(28)]
    f.write(q8.HEADER.pack(q8.MAGIC, *modes))
    for k, shape in q8.schema():
        i = int(k.split('.')[2]) if k.startswith('model.layers.') else None
        if i in layers and k == key(i, 'mlp.gate_proj'):
            f.write(layers[i][1])
        elif i in layers and k == key(i, 'mlp.up_proj'):
            continue
        else:
            t = m.w[k]
            require(t.dtype == BF and tuple(t.shape) == shape, k)
            q8.write_tensor(f, t)
            raw += t.numel()*2
    actual = f.tell()
    require(actual == q8.HEADER.size + raw + sum(v['bytes'] for v in ledger.values()), 'ledger')
    return dict(bytes=actual, sha256=digest(f.getbuffer()), header_bytes=q8.HEADER.size, untouched_bytes=raw,
                layers=ledger, tied=True, teacher_sha256=q8.MODEL,
                model_elements=sum(math.prod(s) for _, s in q8.schema()))


def load(f, root, device):
    f.seek(0)
    require(sys.byteorder == 'little', 'requires LE')
    w = {}
    magic, *modes = q8.HEADER.unpack(f.read(q8.HEADER.size))
    require(magic == q8.MAGIC and max(modes) <= DIRECT, 'bad header')
    for k, shape in q8.schema():
        i = int(k.split('.')[2]) if k.startswith('model.layers.') else None
        if i is not None and modes[i] and k == key(i, 'mlp.gate_proj'):
            w[k], w[key(i, 'mlp.up_proj')] = read_layer(f, modes[i], shape, i, device)
        elif k not in w:
            w[k] = q8.read_tensor(f, shape, device)
        require(w[k].dtype == BF and tuple(w[k].shape) == shape, k)
    require(not f.read(1), 'trailing bytes')
    m = q8.Model.__new__(q8.Model)
    m._init(root, w, digest(f.getbuffer()))
    return m


def train(arm, m, data, pos, cfg, log):
    dev = m.device
    start = stamp(dev)
    agent, search = make_agent(arm, m, data, pos, cfg)
    mods = mods_for(agent.weights, cfg['layers']) if agent is not None else None
    steps = 0 if arm in ('bf16', 'base') else cfg['steps']
    if steps:
        params = list(agent.parameters())
        opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=0)
    search['seconds'] = stamp(dev)-start
    events, metrics, candidates = [], [], []
    best = None
    train_s = 0.
    for step in range(steps+1):
        if steps and step % (steps//8) == 0 and step <= 6*steps//8:
            t = stamp(dev)
            with torch.no_grad():
                change = agent.event(step, opt)
            opt.state.clear()
            event = dict(step=step, reset=True, change=change, seconds=stamp(dev)-t)
            events.append(event)
            log('event', event)
        if step in (7*steps//8, steps):
            t = stamp(dev)
            layers, ledger, stats = snapshot(agent, cfg, dev)
            nll = fit_nll(m, data, pos['inner'], mods)
            require(math.isfinite(nll), 'nonfinite inner NLL')
            candidate = dict(step=step, nll=nll, seconds=stamp(dev)-t,
                             layers=ledger, inner_tokens=len(pos['inner'])*512)
            candidates.append(candidate)
            log('candidate', candidate)
            if best is None or nll < best[0]['nll']:
                best = (candidate, layers, stats)
        if step == steps:
            break
        t = stamp(dev)
        opt.zero_grad(set_to_none=True)
        b = cfg['batch']
        rows = pos['train'][step*b:(step+1)*b]
        x, y = [torch.stack([v[j, a:a+cfg['length']] for j, a in rows]).to(dev)
                for v in data[:2]]
        losses = backward(m, x, y, mods, cfg['loss'] == 'joint')
        gn = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        metrics.append([*losses.tolist(), float(gn)])
        train_s += stamp(dev)-t
        if (step+1) % max(1, steps//8) == 0:
            log('train', dict(step=step+1, loss=metrics[-1], train_s=train_s))
    candidate, layers, stats = best
    return layers, dict(chosen=candidate, candidates=candidates, stats=stats, search=search,
                        updates=steps, train_tokens=steps*cfg['length']*cfg['batch'],
                        train_s=train_s, events=events, metrics=metrics,
                        metrics_fields=['loss', 'ce', 'kl', 'grad_norm'])


def evaluate(arm, m, data, pos, cfg, out, log):
    dev = m.device
    torch.manual_seed(cfg['seed'])
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    start = stamp(dev)
    layers, info = train(arm, m, data, pos, cfg, log)
    with io.BytesIO() as path:
        t = stamp(dev)
        ledger = pack(m, layers, info['chosen']['layers'], path)
        ledger['pack_hash_s'] = stamp(dev)-t
        t = stamp(dev)
        loaded = load(path, m.root, dev)
        ledger['load_decode_hash_s'] = stamp(dev)-t
        require(loaded.model_sha256 == ledger['sha256'], 'student hash changed')
        if layers:
            compact = bytes(path.getbuffer()[:q8.HEADER.size]) + b''.join(layers[i][1] for i in sorted(layers))
            ledger.update(compact_sha256=digest(compact), compact_bytes=len(compact))
            if cfg.get('keep_sections'):
                target = out/(arm+'.q8')
                with target.open('xb') as f:
                    f.write(compact)
                q8.verify(target, ledger['compact_sha256'])
    nll = fit_nll(loaded, data, pos['inner'])
    require(abs(nll-info['chosen']['nll']) <= 1e-6, 'reload fit NLL mismatch')
    log('reloaded', dict(nll=nll, bytes=ledger['bytes'], sha256=ledger['sha256']))
    result = dict(arm=arm, cfg=cfg, ledger=ledger, reloaded_inner_nll=nll, **info)
    if not cfg['fit_only']:
        t = stamp(dev)
        score = loaded.score(batch=cfg['eval_batch'])
        sec = stamp(dev)-t
        require(score['full'] and len(score['articles']) == 60 and score['n_tokens'] == 262090,
                'select coverage')
        result.update(score, select_s=sec, select_labels_per_s=score['n_tokens']/sec,
                      labels_per_s_with_load=score['n_tokens']/(sec+ledger['load_decode_hash_s']))
    result['wall_s'] = stamp(dev)-start
    if dev.type == 'cuda':
        result.update(peak_allocated=torch.cuda.max_memory_allocated(dev),
                      peak_reserved=torch.cuda.max_memory_reserved(dev))
    return result


def seal(path, payload):
    require(not path.exists(), 'receipt exists')
    temp = path.with_suffix('.part')
    with temp.open('xb') as f:
        f.write(encode(dict(payload=payload, sha256=digest(encode(payload)))))
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def unseal(path):
    record = json.loads(path.read_bytes())
    require(record['sha256'] == digest(encode(record['payload'])), 'corrupt receipt')
    return record['payload']


def run(cfg, out, m, data, source):
    pos = positions(cfg, data)
    registration = dict(cfg=cfg, positions=pos, source=source, torch=str(torch.__version__),
                        device=str(m.device), inputs=dict(model=q8.MODEL, config=q8.CONFIG,
                                                         fit=q8.PANELS['fit'], select=q8.PANELS['select']))
    binding = digest(encode(registration))
    path = out/'registration.json'
    if not out.exists():
        out.mkdir(parents=True)
        seal(path, registration)
    require(digest(encode(unseal(path))) == binding, 'different registration')
    previous = binding
    results = []
    gap = False
    for arm in cfg['arms']:
        receipt = out/(arm+'.json')
        journal = out/(arm+'.jsonl')
        if receipt.exists():
            require(not gap, 'noncontiguous receipts')
            row = unseal(receipt)
            if arm != 'bf16' and cfg.get('keep_sections'):
                q8.verify(out/(arm+'.q8'), row['ledger']['compact_sha256'])
            require(row['previous'] == previous and row['journal'] == q8.sha(journal)
                    and row['arm'] == arm and row['cfg'] == cfg, 'receipt binding')
        else:
            gap = True
            require(not journal.exists() and not receipt.with_suffix('.part').exists(),
                    'interrupted arm, keep evidence and use new output')
            with journal.open('x', encoding='utf-8') as f:
                def log(kind, value):
                    f.write(encode(dict(kind=kind, value=value, time=time.time())).decode()+'\n')
                    f.flush()
                log('start', dict(arm=arm, previous=previous))
                try:
                    row = evaluate(arm, m, data, pos, cfg, out, log)
                    log('complete', digest(encode(row)))
                except Exception:
                    log('error', traceback.format_exc())
                    raise
            row.update(previous=previous, journal=q8.sha(journal))
            seal(receipt, row)
        previous = q8.sha(receipt)
        results.append(dict(arm=arm, sha256=previous, inner=row['reloaded_inner_nll'],
                            bytes=row['ledger']['bytes'], ppl=row.get('ppl')))
        print(encode(results[-1]).decode(), flush=True)
    mixed = [r for r in results if r['arm'] in ('mixed', 'fast_mixed')]
    summary = dict(binding=binding, results=results,
                   best_mixed=min(mixed, key=lambda r: r['inner'])['arm'] if mixed else None)
    final = out/'summary.json'
    if not final.exists():
        seal(final, summary)
    require(unseal(final) == summary, 'inconsistent summary')


def options():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='.')
    p.add_argument('--out', required=True)
    p.add_argument('--model')
    p.add_argument('--layers', default='4,12,20,24')
    p.add_argument('--arms', default='bf16,base,fast_mixed,mixed')
    p.add_argument('--seed', type=int, default=81271)
    p.add_argument('--loss', choices=('ce', 'joint'), default='ce')
    p.add_argument('--steps', type=int, default=96)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--eval-batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--codec', default='gate')
    p.add_argument('--fit-only', action='store_true')
    p.add_argument('--keep-sections', action='store_true')
    cfg = vars(p.parse_args())
    cfg['layers'] = list(map(int, cfg['layers'].split(',')))
    cfg['arms'] = cfg['arms'].split(',')
    require(cfg['layers'] == sorted(set(cfg['layers'])) and set(cfg['layers']) <= set(range(28))
            and all(a.isidentifier() for a in cfg['arms']) and len(set(cfg['arms'])) == len(cfg['arms'])
            and cfg['steps'] >= 8 and cfg['steps'] % 8 == 0 and 1 <= cfg['length'] <= 512
            and min(cfg['batch'], cfg['eval_batch'], cfg['lr']) > 0, 'arguments')
    return cfg


if __name__ == '__main__':
    cfg = options()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    directory = Path(__file__).resolve().parent
    files = ['score.py', 'q8.py']
    if set(cfg['arms']) - set(CONTROLS):
        files.extend(['mechanism.py', 'q8_policy.py'])
    source = {name: q8.sha(directory/name) for name in files}
    source.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    run(cfg, Path(cfg['out']), q8.Model(cfg['root'], model=cfg['model']), q8.panel(cfg['root'], 'fit'), source)
