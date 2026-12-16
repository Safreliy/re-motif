"""Counterfactual hierarchy splits. Only train tokens enter this module."""
from collections import Counter
from dataclasses import replace
from itertools import combinations
from random import Random
import time

import torch
import torch.nn.functional as F

if __package__:
    from .hierarchy import Hierarchy
else:
    from hierarchy import Hierarchy


def build(cfg):
    if not cfg.stage_skip or cfg.stage_scale != "dense":
        raise ValueError("D requires hier_both")
    ffn = Hierarchy(replace(cfg, kind="hier"))
    if set(Counter(ffn.routes.flatten().tolist()).values()) != {3}:
        raise ValueError("D requires three uses per primitive")
    ffn.kind = "evolution"
    # Reserve two slots without consuming RNG or changing the eight originals.
    for name in ("up", "down"):
        w = getattr(ffn.bank, name)
        setattr(ffn.bank, name, torch.nn.Parameter(
            torch.cat((w.detach(), torch.zeros_like(w[:2])))))
    return ffn


def gradient_choice(groups, grams):
    """XIII split rule. Orient bipartition so the new slot is the singleton."""
    cos = torch.stack(grams).median(0).values.cpu().tolist()
    value, parent, i, j = min((cos[i][j], a, i, j)
                              for a, sites in groups.items()
                              for i, j in combinations(sites, 2))
    k, = set(groups[parent]) - {i, j}
    return dict(parent=parent, site=i if cos[k][j] > cos[k][i] else j,
                anchors=[i, j], median_cos=value)


@torch.no_grad()
def split(ffn, opt, parent, child, site):
    for p in (ffn.bank.up, ffn.bank.down):
        state = opt.state[p]
        for a in (p, state["exp_avg"], state["exp_avg_sq"]):
            a[child].copy_(a[parent])
    ffn.routes.view(-1)[site] = child


def snapshot(model, opt):
    tensors = list(model.state_dict().values())
    for state in opt.state.values():
        tensors.extend(v for v in state.values() if torch.is_tensor(v))
    saved = [(x, x.detach().clone()) for x in tensors]

    @torch.no_grad()
    def restore():
        for x, old in saved:
            x.copy_(old)
        opt.zero_grad(set_to_none=True)

    return restore


class Evolution:
    def __init__(self, model, steps, seed, rule, probe_batch=4, causal=False):
        if rule not in ("loss", "gradient", "random", "unchanged") or steps < 4:
            raise ValueError((rule, steps))
        self.model, self.ffn = model, model.ffn
        self.steps, self.seed, self.rule = steps, seed, rule
        self.schedule = (steps // 4, steps // 2)
        self.probe_batch = probe_batch
        self.lineage = []
        self.causal = causal

    def bind(self, train, b, t, amp):
        # Two forks of 3 adaptation batches + one scoring batch; one final batch.
        self.amp = amp
        self.n = n = min(self.probe_batch, b) * t
        self.start = len(train) - 9 * (n + 1)
        if self.start <= self.steps * b * t:
            raise ValueError("D requires train tail disjoint from main training")
        self.batches = [(w[:-1].view(-1, t), w[1:].view(-1, t))
                        for w in train[self.start:].split(n + 1)]

        if self.causal:
            self.full = b*t
            self.extra_start = self.start - 2*72*(self.full+1)
            if self.extra_start <= self.steps*self.full:
                raise ValueError("D causal tail overlaps main training")
            self.batches.extend((w[:-1].view(b,t), w[1:].view(b,t))
                                for w in train[self.extra_start:self.start].split(self.full+1))

    def state_dict(self):
        return dict(lineage=list(self.lineage))

    def load_state_dict(self, state):
        self.lineage = list(state["lineage"])

    def before_step(self, step):
        pass

    def _loss(self, index):
        x, y = self.batches[index]
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return F.cross_entropy(self.model(x).flatten(0, 1), y.flatten())

    def _adapt(self, opt, start, record=False):
        grams = []
        pending = []

        def capture(layer, down):
            def save(grad):
                pending[layer] = grad.detach().float().flatten(1)
            down.register_hook(save)

        def hook(module, args):
            pending.append(None)
            return (*args, len(pending) - 1, capture)

        handle = self.ffn.bank.register_forward_pre_hook(hook) if record else None
        try:
            for index in range(start, start + 3):
                opt.zero_grad(set_to_none=True)
                self._loss(index).backward()
                if record:
                    g = F.normalize(torch.cat(pending), dim=1)
                    grams.append(g @ g.T)
                    pending.clear()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
                opt.step()
        finally:
            if handle:
                handle.remove()
        with torch.no_grad():
            return self._loss(start + 3), grams

    def _causal(self, opt, index, candidates, choices, child, restore):
        """Compare downstream effects at a shared prefix. Never used for selection."""
        start = 9 + 72*index
        trials = []
        begin = time.perf_counter()

        @torch.no_grad()
        def score():
            return torch.stack([self._loss(i) for i in range(start+64, start+72)]).tolist()

        try:
            for name in ("unchanged", "loss", "gradient", "random", "repeat_unchanged"):
                restore()
                choice = choices.get(name)
                if choice is not None:
                    a, i = candidates[choice]
                    split(self.ffn, opt, a, child, i)
                for batch in range(start, start+64):
                    opt.zero_grad(set_to_none=True)
                    self._loss(batch).backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
                    opt.step()
                row = dict(rule=name, selected=choice, nll=score())
                if choice is not None:
                    self.ffn.routes.view(-1)[i] = a
                    row["pruned_nll"] = score()
                trials.append(row)
        finally:
            restore()
        return dict(trials=trials, train_offset=self.extra_start+72*index*(self.full+1),
                    adapt_tokens=5*64*self.full, score_tokens=8*8*self.full,
                    batch_tokens=self.full, seconds=time.perf_counter()-begin)

    def _fork(self, opt, index):
        ids = self.ffn.routes.flatten().tolist()
        groups = {a: [i for i, x in enumerate(ids) if a == x]
                  for a, count in sorted(Counter(ids).items()) if count == 3}
        if self.rule == "unchanged" and index:
            groups.pop(min(groups))
        candidates = [(a, i) for a in groups for i in groups[a]]
        child = self.model.cfg.blocks + index
        restore = snapshot(self.model, opt)
        scores = []
        try:
            base, grams = self._adapt(opt, index * 4, True)
            for parent, site in candidates:
                restore()
                split(self.ffn, opt, parent, child, site)
                loss, _ = self._adapt(opt, index * 4)
                scores.append(loss)
        finally:
            restore()
        values = torch.stack([base, *scores])
        if not values.isfinite().all().item():
            raise FloatingPointError("nonfinite D probe")
        baseline, *losses = values.tolist()
        grad = gradient_choice(groups, grams)
        choices = dict(loss=losses.index(min(losses)),
                       gradient=candidates.index((grad["parent"], grad["site"])),
                       random=Random(self.seed * 100 + index).randrange(len(scores)))
        extra = {}
        if self.causal:
            extra["causal"] = self._causal(opt, index, candidates, choices, child, restore)
        selected = choices.get(self.rule)
        if selected is not None:
            parent, site = candidates[selected]
            split(self.ffn, opt, parent, child, site)
            self.lineage.append(dict(parent=parent, child=child, site=site,
                                     step=self.schedule[index]))
        return dict(op="fork", **extra, baseline=baseline, gradient=grad, choices=choices,
                    selected=selected, rule=self.rule, lineage=list(self.lineage),
                    probes=[dict(parent=a, site=i, nll=v, delta_nll=v-baseline)
                            for (a, i), v in zip(candidates, losses)],
                    train_offset=self.start + 4 * index * (self.n + 1),
                    adapt_tokens=(1+len(scores))*3*self.n,
                    score_tokens=(1+len(scores))*self.n, batch_tokens=self.n,
                    lr=opt.param_groups[0]["lr"], active=len(self.ffn.routes.unique()))

    @torch.no_grad()
    def _intervene(self):
        routes = self.ffn.routes
        results = []
        base = self._loss(8).item()
        for edge in self.lineage:
            a, b = edge["parent"], edge["child"]
            params = self.ffn.bank.up, self.ffn.bank.down
            old = [p[a].clone() for p in params]
            original = routes.clone()
            try:
                routes[original == b] = a
                prune = self._loss(8).item()
                for p in params:
                    p[a].lerp_(p[b], 1/3)
                merge = self._loss(8).item()
                for p, w in zip(params, old):
                    p[a].copy_(w)
                routes[original == a] = b
                swap = self._loss(8).item()
            finally:
                routes.copy_(original)
                for p, w in zip(params, old):
                    p[a].copy_(w)
            results.append(dict(**edge, prune=prune, merge=merge, swap=swap))
        return dict(op="intervene", baseline=base, nll=results,
                    train_offset=self.start + 8*(self.n+1),
                    score_tokens=(1+3*len(results))*self.n, batch_tokens=self.n)

    def after_step(self, step, optimizer):
        if step not in self.schedule and step != self.steps:
            return []
        device = self.ffn.routes.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        event = (self._intervene() if step == self.steps else
                 self._fork(optimizer, self.schedule.index(step)))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        event["seconds"] = time.perf_counter() - start
        return [event]
