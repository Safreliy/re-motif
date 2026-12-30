"""Shared Q9 runner, flat deployment alongside the five original Q8 modules."""
import argparse
import copy
import gc
import io
import json
import math
import re
from pathlib import Path
import sys
import time
import traceback

import torch
import torch.nn.functional as F
import q8
from q8 import BF, require, key
import score
from score import stamp, encode, digest, seal, unseal, CAP
import scalar9
from feedback import positions

Q8 = ('fast_mixed', 'mixed', 'A', 'base', 'bf16')
Q9 = 6
FILES = ('cache_bootstrap.py', 'score9.py', 'score.py', 'q8.py', 'scalar9.py',
         'feedback.py', 'mechanism.py', 'q8_policy.py', 'mechanism9.py')
LABELS = {
    'select': (60, 262090, '8d75e2a52d9e2c78dee70d77362e17cbe7ed331c6d52405eb606c96c11a8984a'),
    'confirm': (51, 219802, '149f1bc3960aee66c687ebdf1201d8c07cc3cc648d97a0d4764864fcc9c5dc0a'),
}


def panel_gate(cfg, source, argv):
    """Bind the exact process command, code, fit protocol, seeds and clock before access."""
    if cfg['fit_only']:
        require('--panel-sha256' not in argv, 'two modes')
        return None
    require(len(argv) > 2 and argv[-2] == '--panel-sha256' and re.fullmatch('[0-9a-f]{64}', argv[-1]),
            'panel registration required')
    sha = argv[-1]
    path = Path(cfg['root'])/('panel9-'+sha+'.json')
    raw = path.read_bytes()
    require(digest(raw) == sha, 'panel registration digest')
    reg = json.loads(raw)
    require(reg['sources'] == {k: source[k] for k in FILES} and
            re.fullmatch('[0-9a-f]{64}', reg['protocol_sha256']), 'panel code')
    seeds = reg['seeds']
    require(len(seeds) == len(set(seeds)) >= 3 and cfg['seed'] in seeds
            and not set(seeds).intersection((81271, 81281, 81293, 94201)), 'panel seeds')
    require(reg['not_before'] <= time.time() < reg['deadline'], 'panel window')
    out = cfg['out']
    require(reg['cfgs'][out] == cfg and reg['seconds'] == cfg['seconds']
            and len(cfg['arms']) == 1 and not cfg['probe'], 'panel configuration')
    arm, = cfg['arms']
    require(set(reg['aliases'][out]) == {arm}, 'panel arm')
    jobs = [j for j in reg['jobs'] if j['args'][1:] == argv[:-2]]
    require(len(jobs) == 1 and jobs[0]['script'] == 'cache_bootstrap.py'
            and jobs[0]['args'][0].replace('\\', '/').split('/')[-1] == 'score9.py', 'panel job')
    source.update(panel_sha256=sha, job_id=jobs[0]['id'])
    return reg


def hash_tensor(t):
    f = io.BytesIO()
    q8.write_tensor(f, t)
    return digest(f.getbuffer())


def prepare(arm, m, data, pos, cfg):
    cfg = dict(cfg, arm=arm)
    if arm in Q8:
        agent, info = score.make_agent(arm, m, data, pos, cfg)
        pairs = getattr(agent, 'pairs', {})
    else:
        direct = arm not in scalar9.ARMS
        if direct:
            import mechanism9
            require(arm in mechanism9.ARMS, 'unknown arm')
        weights = {i: m.weights(i) for i in cfg['layers']}
        pairs, trace, budgets, xs = {}, {}, {}, {}
        if arm != 'dense':
            xs = score.calibrate(m, data[0][pos['calibration']], cfg['layers'])
            for i, (g, u, d) in weights.items():
                budget = mechanism9.budget(cfg, i) if direct else scalar9.budget(arm, len(g), cfg['cap'])
                require(0 <= budget <= CAP, 'allocation budget')
                budgets[i] = budget
                plan = q8.fit(g, u, d, xs[i], tune=True)
                pairs[i] = plan.allocate(budget, 'mixed', cfg['rounds'])
                trace[i] = getattr(plan, 'trace', [])
                del plan
        build = mechanism9.build if direct else scalar9.Scalar
        agent = build(arm, pairs, weights, xs, cfg)
        if cfg.get('rest_norm'):
            require(direct, 'rest-norm needs a direct Q9 codec')
            for layer in agent.layers.values():
                require(len(layer.rest) == 2, 'rest-norm requires partial replacement')
                layer.rest = torch.nn.ModuleList([scalar9.RestNorm(p.q) for p in layer.rest])
        info = dict(budget=budgets, trace=trace, calibration_tokens=len(pos['calibration'])*512 if xs else 0)
    info['mask_sha256'] = {str(i): hash_tensor(p.mask.byte()) for i, p in pairs.items()}
    return agent, info


def read_layer(f, mode, shape, i, device):
    if mode == Q9:
        import mechanism9
        return mechanism9.read(f, i, device)
    if mode >= scalar9.DENSE:
        return scalar9.read(f, mode, shape, device)
    require(0 < mode <= score.DIRECT, 'invalid layer mode')
    return score.read_layer(f, mode, shape, i, device)


@torch.no_grad()
def snapshot(agent, arm, cfg, dev):
    layers, ledger = {}, {}
    stats = copy.deepcopy(agent.stats()) if agent is not None else {}
    for i in cfg['layers'] if agent is not None else ():
        s = stats[str(i)]
        if arm == 'A':
            mode = score.DIRECT
            layer = agent.layers[str(i)]
            s['rows_sha256'] = hash_tensor(layer.selected.int())
            s['mask_sha256'] = hash_tensor(layer.mask.byte())
        elif arm in Q8:
            mode = q8.MODES.index(agent.pairs[i].mode)
        else:
            mode = agent.mode if arm in scalar9.ARMS else Q9
        f = io.BytesIO()
        agent.write(f, i)
        blob = f.getvalue()
        layers[i] = mode, blob
        f.seek(0)
        g, u = agent.weights(i)
        rg, ru = read_layer(f, mode, g.shape, i, dev)
        require(not f.read(1) and all(t.dtype == BF for t in (g, u, rg, ru))
                and torch.equal(g.view(torch.int16), rg.view(torch.int16))
                and torch.equal(u.view(torch.int16), ru.view(torch.int16)), f'codec parity {i}')
        if mode in (score.DIRECT, Q9):
            rows = s['rows_sha256']
            require(len(rows) == 64 and len(bytes.fromhex(rows)) == 32, 'row digest')
        base = g.numel()
        ledger[str(i)] = dict(mode=mode, bytes=len(blob), sha256=digest(blob), base_bytes=base,
                              extra_bytes=len(blob)-base, gate_up_elements=g.numel()*2,
                              rows_sha256=s.get('rows_sha256'))
    if arm != 'dense':
        require(sum(v['extra_bytes'] for v in ledger.values()) <= cfg['cap']*len(ledger), 'total cap')
    return layers, ledger, stats


def load(f, root, device):
    """Independent decoder. The inputs are the student stream and architecture only."""
    f.seek(0)
    require(sys.byteorder == 'little', 'requires LE')
    w = {}
    magic, *modes = q8.HEADER.unpack(f.read(q8.HEADER.size))
    require(magic == q8.MAGIC and max(modes) <= max(scalar9.FORMATS), 'bad header')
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


@torch.no_grad()
def measure(m, data, ids, batch, mods=None):
    x, y, doc = data
    ids = torch.as_tensor(ids, dtype=torch.long)
    require(ids.ndim == 1 and ids.numel() == ids.unique().numel() > 0
            and int(ids.min()) >= 0 and int(ids.max()) < len(x), 'window ids')
    labels, docs = y[ids], doc[ids]
    counts = labels.ne(-100).sum(1)
    sums = []
    for rows in ids.split(batch):
        h = m.forward(m.head[x[rows].to(m.device)], 0, mods)
        for a, b in zip(h, y[rows].to(m.device)):
            sums.append(F.cross_entropy(F.linear(a, m.head).float(), b, reduction='none').double().sum())
    sums = torch.stack(sums).cpu()
    require(bool(sums.isfinite().all()) and bool((counts > 0).all()), 'invalid NLL')
    articles = [dict(id=int(i), n_tokens=int(counts[docs == i].sum()), nll_sum=float(sums[docs == i].sum()))
                for i in docs.unique()]
    nll = float(sums.sum()) / int(counts.sum())
    return dict(articles=articles, nll=nll, nll_sum=float(sums.sum()), ppl=math.exp(nll),
                n_tokens=int(counts.sum()), windows=len(ids), labels_sha256=hash_tensor(labels[labels.ne(-100)].int()),
                docs_sha256=hash_tensor(docs.int()))


def optimizer(agent, cfg):
    groups = (agent.param_groups() if hasattr(agent, 'param_groups')
              else [dict(params=list(agent.parameters()), lr=cfg['lr'])])
    if cfg.get('rest_norm'):
        scales = [p.scale for layer in agent.layers.values() for p in layer.rest]
        selected = set(scales)
        for group in groups:
            group['params'] = [p for p in group['params'] if p not in selected]
        groups.append(dict(name='norm_scale', params=scales, lr=cfg['scale_lr'] or cfg['lr']))
    elif cfg['scale_lr'] and not isinstance(agent, scalar9.Scalar):
        # Q8 Affine and Projection both use b*(1+db/8). Scale the optimizer
        # step and epsilon in db units. Clip in physical relative-scale units.
        db = {p for k, p in agent.named_parameters() if k.endswith('.db') and p.requires_grad}
        require(db or cfg['rows'] == 3072, 'expected trainable Q8 relative scales')
        rest = []
        for group in groups:
            rest.extend(p for p in group['params'] if p in db)
            group['params'] = [p for p in group['params'] if p not in db]
        groups = [g for g in groups if g['params']]
        if rest:
            groups.append(dict(name='relative_scale_x8', params=rest, lr=8*cfg['scale_lr'], eps=1.e-8/8))
    params = [p for group in groups for p in group['params'] if p.requires_grad]
    require(len(params) == len(set(params)) and set(params) == {p for p in agent.parameters() if p.requires_grad},
            'optimizer coverage')
    opt = torch.optim.AdamW(groups, lr=cfg['lr'], weight_decay=0)
    rates = [g['lr'] for g in opt.param_groups]
    meta = [dict(name=g.get('name', str(j)), lr=g['lr'], eps=g['eps'],
                 trainable=sum(p.numel() for p in g['params'] if p.requires_grad))
            for j, g in enumerate(opt.param_groups)]
    return opt, params, rates, meta


def multiplier(cfg, fraction, step):
    warm = cfg['warmup']
    if warm and step < warm:
        return (step+1)/warm
    if cfg['schedule'] == 'constant':
        return 1.
    return .1 + .45*(1+math.cos(math.pi*min(1., fraction)))


def phase_due(step, elapsed, phases, budget, clock, completed):
    if completed >= 7:
        return False
    if clock == 'elapsed':
        # At most one event per actual update, even if initialization is slow.
        return elapsed >= completed*budget/8
    return step in phases


@torch.no_grad()
def first_update(agent, layers, before):
    """RMS of actual hard updates, including the effect of rounding."""
    out = {}
    for i in layers:
        group = getattr(agent, 'layers', {})
        ids = getattr(group[str(i)], 'selected', None) if str(i) in group else None
        fields = {}
        for name, a, b in zip(('gate', 'up'), before[i], agent.weights(i)):
            a, b = a.float(), b.float()
            scopes = {'all': slice(None)}
            if ids is not None:
                mask = torch.zeros(len(a), device=a.device, dtype=torch.bool)
                mask[ids] = True
                scopes.update(selected=mask, rest=~mask)
            for scope, keep in scopes.items():
                base = a[keep]
                delta = b[keep]-base
                fields[name+'_'+scope] = dict(elements=base.numel(), changed=int(delta.ne(0).sum()),
                                               before_sq=float(base.square().sum()),
                                               delta_sq=float(delta.square().sum()))
        out[str(i)] = fields
    return out


def train(arm, m, data, pos, cfg, log, start):
    dev = m.device
    agent, search = prepare(arm, m, data, pos, cfg)
    mods = score.mods_for(agent.weights, cfg['layers']) if agent is not None else None
    steps = 0 if arm in ('bf16', 'base') else cfg['steps']
    if steps:
        opt, params, rates, search['groups'] = optimizer(agent, cfg)
        search['trainable'] = sum(p.numel() for p in params)
    search['seconds'] = stamp(dev)-start
    log('init', search)
    events, metrics, candidates = [], [], []
    best = None
    train_s = 0.
    budget = cfg['seconds']
    checks = set(cfg['checkpoints']) | {0, steps}
    phases = {j*steps//8 for j in range(7)}
    peak_step = peak_check = 0.
    for step in range(steps+1):
        elapsed = stamp(dev)-start
        stop = step == steps or (budget and step and elapsed+1.15*peak_check+2*peak_step >= budget)
        if steps and not (stop and step) and phase_due(
                step, elapsed, phases, budget, cfg['event_clock'], len(events)):
            t = stamp(dev)
            with torch.no_grad():
                change = agent.event(step, opt)
            if cfg['reset']:
                opt.state.clear()
            event = dict(step=step, reset=cfg['reset'], change=change, seconds=stamp(dev)-t,
                         phase=len(events), elapsed_s=t-start)
            events.append(event)
            log('event', event)
        if step in checks or stop:
            t = stamp(dev)
            panel = measure(m, data, pos['inner'], cfg['eval_batch'], mods)
            improve = best is None or panel['nll'] < best[0]['nll']
            if improve:
                layers, ledger, stats = snapshot(agent, arm, cfg, dev)
            now = stamp(dev)
            peak_check = max(peak_check, now-t)
            row = dict(step=step, seconds=now-t, elapsed_s=now-start, train_s=train_s,
                       inner_tokens=panel['n_tokens'], **panel)
            if improve:
                row['layers'] = ledger
                best = row, layers, stats
            candidates.append(row)
            log('candidate', row)
            if stop or (budget and now-start+1.15*peak_check+2*peak_step >= budget):
                break
        t = stamp(dev)
        fraction = ((t-start)/budget if budget else step/steps)
        factor = multiplier(cfg, fraction, step)
        for g, rate in zip(opt.param_groups, rates):
            g['lr'] = rate*factor
        opt.zero_grad(set_to_none=True)
        b = cfg['batch']
        rows = pos['train'][step*b:(step+1)*b]
        require(len(rows) == b, 'train exhausted')
        x, y = [torch.stack([v[j, a:a+cfg['length']] for j, a in rows]).to(dev) for v in data[:2]]
        if cfg['probe'] and step == 0:
            with torch.no_grad():
                before = {i: tuple(w.clone() for w in agent.weights(i)) for i in cfg['layers']}
        losses = score.backward(m, x, y, mods, cfg['loss'] == 'joint')
        scales = opt.param_groups[-1] if opt.param_groups[-1].get('name') == 'relative_scale_x8' else None
        if scales:
            physical = [p.grad for p in scales['params'] if p.grad is not None]
            if physical:
                torch._foreach_mul_(physical, 8.)
        gn = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if scales and physical:
            torch._foreach_mul_(physical, .125)
        opt.step()
        if cfg['probe'] and step == 0:
            search['first_update'] = first_update(agent, cfg['layers'], before)
            del before
            log('probe', search['first_update'])
        values = [*losses.tolist(), float(gn), factor]
        dt = stamp(dev)-t
        train_s += dt
        # Include loop bookkeeping and synchronization before the update.
        peak_step = max(peak_step, dt + (t-start-elapsed))
        metrics.append(values + [dt])
        if (step+1) % max(1, min(96, steps//8)) == 0:
            log('train', dict(step=step+1, loss=values, train_s=train_s))
    candidate, layers, stats = best
    fit_s = stamp(dev)-start
    return layers, dict(chosen=candidate, candidates=candidates, stats=stats, search=search,
                        updates=step, train_tokens=step*cfg['length']*cfg['batch'],
                        train_s=train_s, fit_s=fit_s, cap_s=budget, within_time=not budget or fit_s <= budget,
                        train_positions_sha256=digest(encode(pos['train'][:step*cfg['batch']])),
                        events=events, metrics=metrics, metrics_fields=['loss', 'ce', 'kl', 'grad_norm', 'lr_factor', 'dt'])


def held(loaded, data, pos, cfg, result, reg, log):
    dev = loaded.device
    for name in ('confirm', 'select'):
        require(reg['not_before'] <= time.time() < reg['deadline'], 'expired panel')
        panel = data if name == 'confirm' else q8.panel(loaded.root, 'select')
        rows = pos['confirm'] if name == 'confirm' else list(range(len(panel[0])))
        t = stamp(dev)
        scores = measure(loaded, panel, rows, cfg['eval_batch'])
        sec = stamp(dev)-t
        require((len(scores['articles']), scores['n_tokens'], scores['labels_sha256']) == LABELS[name],
                f'{name} coverage')
        a, b = q8.PANELS['fit' if name == 'confirm' else 'select']
        scores.update(split=name, full=True, data_sha256=a, offsets_sha256=b,
                      model_sha256=loaded.model_sha256, teacher_sha256=q8.MODEL)
        if name == 'confirm':
            result.update(confirm=scores, confirm_s=sec)
        else:
            result.update(scores, select_s=sec, select_labels_per_s=scores['n_tokens']/sec,
                          labels_per_s_with_load=scores['n_tokens']/(sec+result['ledger']['load_decode_hash_s']))
        log(name, scores)


def benchmark(loaded, data, pos, cfg, replay):
    # Replay already exercised exactly this shape. Includes scoring and CPU transfers.
    dev = loaded.device
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
        base = torch.cuda.memory_allocated(dev)
    times = []
    for _ in range(cfg['bench']):
        t = stamp(dev)
        row = measure(loaded, data, pos['inner'], cfg['eval_batch'])
        times.append(stamp(dev)-t)
        require(row['labels_sha256'] == replay['labels_sha256'] and
                abs(row['nll']-replay['nll']) <= 1e-6, 'warm discrepancy')
    n = replay['n_tokens']
    bench = dict(panel='inner', n_tokens=n, seconds=times, labels_per_s=n*len(times)/sum(times),
                 decoded_tensor_bytes=sum(w.numel()*w.element_size() for w in loaded.w.values()))
    if dev.type == 'cuda':
        bench.update(peak_above_resident=torch.cuda.max_memory_allocated(dev)-base, resident_allocated=base)
    return bench


def release_teacher(m, loaded):
    """Single-arm process only. Release references, leaving allocator caches untouched."""
    dev = loaded.device
    require(m is not loaded and m.w is not loaded.w and m.head.data_ptr() != loaded.head.data_ptr(),
            'teacher and student alias')
    t = stamp(dev)
    gc.collect()
    report = dict(teacher_tensor_bytes=sum(w.numel()*w.element_size() for w in m.w.values()))
    if dev.type == 'cuda':
        report['both_allocated'] = torch.cuda.memory_allocated(dev)
    del m.head, m.w, m.sin, m.cos
    gc.collect()
    report['seconds'] = stamp(dev)-t
    if dev.type == 'cuda':
        report['student_allocated'] = torch.cuda.memory_allocated(dev)
        report['freed_bytes'] = report['both_allocated']-report['student_allocated']
        require(report['freed_bytes'] >= report['teacher_tensor_bytes'], 'incomplete teacher release')
    return report


def evaluate(arm, m, data, pos, cfg, out, log, reg=None):
    dev = m.device
    start = stamp(dev)
    torch.manual_seed(cfg['seed'])
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(dev)
    layers, info = train(arm, m, data, pos, cfg, log, start)
    with io.BytesIO() as path:
        t = stamp(dev)
        ledger = score.pack(m, layers, info['chosen']['layers'], path)
        ledger['pack_hash_s'] = stamp(dev)-t
        t = stamp(dev)
        loaded = load(path, m.root, dev)
        ledger['load_decode_hash_s'] = stamp(dev)-t
        ledger['reload_sha256'] = loaded.model_sha256
        require(loaded.model_sha256 == ledger['sha256'], 'student hash changed')
    replay = measure(loaded, data, pos['inner'], cfg['eval_batch'])
    diff = abs(replay['nll']-info['chosen']['nll'])
    require(diff <= 1.e-6 and replay['labels_sha256'] == info['chosen']['labels_sha256'], 'reload mismatch')
    log('reloaded', dict(nll=replay['nll'], bytes=ledger['bytes'], sha256=ledger['sha256']))
    result = dict(arm=arm, cfg=cfg, ledger=ledger, reloaded_inner_nll=replay['nll'], replay_abs=diff, **info)
    result['ready_s'] = stamp(dev)-start
    if cfg['student_only']:
        require(cfg['arms'] == [arm], 'cannot release multi-arm teacher')
        result['release'] = release_teacher(m, loaded)
    if cfg['inner_full']:
        result['inner_full'] = measure(loaded, data, pos['inner_full'], cfg['eval_batch'])
    if not cfg['fit_only']:
        require(reg is not None and cfg == reg['cfgs'][cfg['out']], 'missing registration')
        held(loaded, data, pos, cfg, result, reg, log)
    if dev.type == 'cuda':
        result.update(peak_allocated=torch.cuda.max_memory_allocated(dev),
                      peak_reserved=torch.cuda.max_memory_reserved(dev))
    if cfg['bench']:
        result['benchmark'] = benchmark(loaded, data, pos, cfg, replay)
        result['benchmark']['teacher_resident'] = not cfg['student_only']
    result['wall_s'] = stamp(dev)-start
    return result


def run(cfg, out, m, data, source, argv=None):
    reg = panel_gate(cfg, source, argv or [])
    pos = positions(cfg, data)
    registration = dict(cfg=cfg, positions=pos, source=source, torch=str(torch.__version__),
                        device=str(m.device), inputs=dict(model=q8.MODEL, config=q8.CONFIG,
                                                         fit=q8.PANELS['fit'], select=q8.PANELS['select']))
    binding = digest(encode(registration))
    out.mkdir(parents=True, exist_ok=False)
    seal(out/'registration.json', registration)
    previous = binding
    results = []
    for arm in cfg['arms']:
        receipt = out/(arm+'.json')
        journal = out/(arm+'.jsonl')
        with journal.open('x', encoding='utf-8') as f:
            def log(kind, value):
                f.write(encode(dict(kind=kind, value=value, time=time.time())).decode()+'\n')
                f.flush()
            log('start', dict(arm=arm, previous=previous))
            try:
                row = evaluate(arm, m, data, pos, cfg, out, log, reg)
                log('complete', digest(encode(row)))
            except Exception:
                log('error', traceback.format_exc())
                raise
        row.update(previous=previous, journal=q8.sha(journal))
        seal(receipt, row)
        require(digest(encode(unseal(receipt))) == digest(encode(row)), 'receipt mismatch')
        previous = q8.sha(receipt)
        results.append(dict(arm=arm, sha256=previous, inner=row['reloaded_inner_nll'],
                            bytes=row['ledger']['bytes'], fit_s=row['fit_s'], within_time=row['within_time']))
        print(encode(results[-1]).decode(), flush=True)
    seal(out/'summary.json', dict(binding=binding, results=results))


def options(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--root', default='.')
    p.add_argument('--out', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--layers', default='2,4,8,12,16,20,24,27')
    p.add_argument('--arms', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--loss', choices=('ce', 'joint'), default='ce')
    p.add_argument('--steps', type=int, default=96)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--eval-batch', type=int, default=4)
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--scale-lr', type=float)
    p.add_argument('--lut-lr', type=float)
    p.add_argument('--bank-lr', type=float)
    p.add_argument('--coord-lr', type=float)
    p.add_argument('--dense-lr', type=float, default=.00002)
    p.add_argument('--schedule', choices=('constant', 'cosine'), default='constant')
    p.add_argument('--warmup', type=int, default=0)
    p.add_argument('--reset', action='store_true')
    p.add_argument('--seconds', type=float)
    p.add_argument('--event-clock', choices=('steps', 'elapsed'), default='steps')
    p.add_argument('--checkpoints', default='0')
    p.add_argument('--codec', default='vq_both')
    p.add_argument('--rows', type=int, default=384)
    p.add_argument('--row-counts')
    p.add_argument('--fanout', type=int, default=4)
    p.add_argument('--rounds', type=int, default=8)
    p.add_argument('--cap', type=int, default=CAP)
    p.add_argument('--reinvest', action='store_true')
    p.add_argument('--placement', default='fixed')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--fit-only', action='store_true')
    mode.add_argument('--panel-sha256')
    p.add_argument('--bench', type=int, default=0)
    p.add_argument('--student-only', action='store_true')
    p.add_argument('--inner-full', action='store_true')
    p.add_argument('--probe', action='store_true')
    p.add_argument('--rest-norm', action='store_true')
    cfg = vars(p.parse_args(argv))
    cfg.pop('panel_sha256')
    require(0 <= cfg['bench'] <= 20, 'benchmark repeats')
    for k in ('layers', 'row_counts', 'checkpoints'):
        if cfg[k] is not None:
            cfg[k] = list(map(int, cfg[k].split(',')))
    cfg['arms'] = cfg['arms'].split(',')
    if cfg['rest_norm']:
        require(not set(cfg['arms']).intersection(Q8 + scalar9.ARMS) and
                all(0 < n < 3072 for n in (cfg['row_counts'] or [cfg['rows']])),
                'rest-norm only for partial Q9 codecs')
    require(not cfg['student_only'] or (len(cfg['arms']) == 1 and cfg['bench']), 'single arm benchmark')
    require(cfg['layers'] and cfg['layers'] == sorted(set(cfg['layers'])) and set(cfg['layers']) <= set(range(28))
            and all(a.isidentifier() for a in cfg['arms']) and len(set(cfg['arms'])) == len(cfg['arms'])
            and cfg['steps'] >= 8 and cfg['steps'] % 8 == 0 and 1 <= cfg['length'] <= 512
            and all(0 <= c <= cfg['steps'] for c in cfg['checkpoints'])
            and 0 <= cfg['warmup'] < cfg['steps'] and 0 <= cfg['rounds'] and 0 < cfg['cap'] <= CAP
            and all(v is None or 0 < v < math.inf for k, v in cfg.items() if k.endswith('lr') or k == 'seconds')
            and min(cfg['batch'], cfg['eval_batch'], cfg['rows'], cfg['fanout']) > 0, 'arguments')
    if 'A' in cfg['arms']:
        require(cfg['codec'] == 'vq_both' and cfg['rows'] == 384 and cfg['placement'] == 'fixed', 'Q8 A scope')
    if cfg['event_clock'] == 'elapsed':
        require(cfg['seconds'] is not None and 'A' not in cfg['arms'], 'elapsed phases require cap and Q9')
    if set(cfg['arms']) & set(Q8):
        require(cfg['rounds'] == 8 and cfg['cap'] == CAP, 'fixed Q8 defaults')
    require(not cfg['fit_only'] or cfg['seed'] not in (190081, 190087, 190093), 'reserved panel seed')
    for name in ['bank_lr', 'coord_lr']:
        if cfg[name] is None:
            del cfg[name]
    return cfg


if __name__ == '__main__':
    started = time.time()
    cfg = options()
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    directory = Path(__file__).resolve().parent
    files = FILES if not cfg['fit_only'] or set(cfg['arms'])-set(Q8)-set(scalar9.ARMS) else FILES[:-1]
    source = {name: q8.sha(directory/name) for name in files}
    source.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    model = q8.Model(cfg['root'], model=cfg['model'])
    data = q8.panel(cfg['root'], 'fit')
    stamp(model.device)
    source.update(started_unix=started, setup_s=time.time()-started)
    run(cfg, Path(cfg['out']), model, data, source, sys.argv[1:])
