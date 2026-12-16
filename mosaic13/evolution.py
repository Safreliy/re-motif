"""Budgeted graph updates for Mosaic. Training steps are one-based."""
import itertools
import random as rng

import torch
import torch.nn.functional as F


def select(op, ids, capacity, grams, salience, draw, ports=None):
    """CPU decision from per-step Gram matrices of per-port gradients."""
    groups = {i: [j for j, k in enumerate(ids) if k == i] for i in sorted(set(ids))}
    cos = grams.median(0).values.tolist()
    pairs = list(itertools.combinations(groups, 2))
    if op == "split":
        candidates = [(a, i, j) for a in groups for i, j in itertools.combinations(groups[a], 2)]
        score = lambda x: cos[x[1]][x[2]]
        a, i, j = draw.choice(candidates) if draw else min(candidates, key=score)
        b = min(set(range(capacity)) - groups.keys())
        others = [k for k in groups[a] if k not in (i, j)]
        moved = [j] + [k for k in others if (draw.random() < .5 if draw else cos[k][j] > cos[k][i])]
        detail = dict(anchors=[i, j], cosines=grams[:, i, j].tolist(),
                      min_cos=min(map(score, candidates)))
    else:
        def similarity(pair):
            a, b = pair
            return sum(cos[i][j] for i in groups[a] for j in groups[b]) / (len(groups[a])*len(groups[b]))

        if ports is not None:
            layers = {k: {i//ports for i in sites} for k, sites in groups.items()}
            pairs = [(a,b) for a,b in pairs if layers[a].isdisjoint(layers[b])]
            if not pairs:
                raise RuntimeError("unmatched replay: no layer-disjoint pair for "+op)
        if op == "merge":
            a, b = draw.choice(pairs) if draw else max(pairs, key=similarity)
        else:
            utility = {k: sum(salience[i] for i in ix) for k, ix in groups.items()}
            if ports is not None:
                a,b = draw.choice(pairs + [(j,i) for i,j in pairs])
            else:
                a = draw.choice(list(groups)) if draw else min(groups, key=utility.get)
                targets = sorted(groups.keys() - {a})
                b = draw.choice(targets) if draw else max(targets, key=lambda k: similarity((a, k)))
        moved = groups[a]
        detail = dict(similarity=similarity((a, b)), max_similarity=max(map(similarity, pairs)))
        if op == "prune":
            detail.update(utility=utility[a], min_utility=min(utility.values()))
    return a, b, moved, detail


class Evolution:
    def __init__(self, model, steps, seed, random=False, adaptive=False, replay=None,
                 operation_seed=None):
        self.ffn = model.ffn
        self.routes = self.ffn.routes
        self.params = [self.ffn.bank.up, self.ffn.bank.down]
        self.capacity = self.params[1].size(0)
        if not (4 <= self.capacity <= self.routes.numel()) or steps < 30:
            raise ValueError("B needs >=30 steps and 4 <= blocks <= calls")
        if operation_seed is not None and (not random or adaptive or type(operation_seed) is not int):
            raise ValueError("operation_seed requires fixed-schedule random B and an integer")
        self.draw = rng.Random(seed if operation_seed is None else operation_seed) if random else None
        self.schedule = {steps*k//10: op for k, op in enumerate(
            "split split merge split prune split".split(), 1)}
        self.adaptive = adaptive
        self.offsets = (20, 10, 0) if adaptive else (0,)
        self.replay = {}
        if adaptive and steps < 230:
            raise ValueError("B-adaptive needs >=230 steps")
        if adaptive and random:
            if not isinstance(replay, list) or len(replay) != 6 or not all(type(x) is bool for x in replay):
                raise ValueError("adaptive random requires six accepted/rejected flags")
            self.replay = dict(zip(self.schedule, replay))
            active = self.capacity - 2
            for step, enabled in self.replay.items():
                if enabled:
                    active += 1 if self.schedule[step] == "split" else -1
                if not self.capacity-2 <= active <= self.capacity:
                    raise ValueError("infeasible replay")
        elif replay is not None:
            raise ValueError("replay only for adaptive random control")
        # Match A with K-2 blocks, without overloading the first two rows.
        k = self.capacity - 2
        slots = torch.arange(self.routes.numel(), device=self.routes.device).view_as(self.routes)
        self.routes.copy_((slots + (slots // k if k > slots.size(1) else 0)) % k)
        if self.routes.unique().numel() != self.capacity - 2:
            raise ValueError("initial route must cover starting bank")
        self.grams, self.salience = [], []
        self.ffn.probe = None
        self.pending = {}

    def state_dict(self):
        return dict(grams=self.grams, salience=self.salience,
                    draw=self.draw.getstate() if self.draw else None)

    def load_state_dict(self, s):
        self.grams = [t.to(self.routes.device) for t in s["grams"]]
        self.salience = [t.to(self.routes.device) for t in s["salience"]]
        if self.draw:
            self.draw.setstate(s["draw"])

    def _probe(self, layer, down):
        def save(grad):
            g = grad.detach().float().flatten(1)
            w = down.detach().float().flatten(1)
            if layer in self.pending:
                g = self.pending[layer][0] + g
            self.pending[layer] = (g, (w*g).sum(1).abs())
        down.register_hook(save)

    def before_step(self, step):
        self.pending.clear()
        if any(step+offset+j in self.schedule for offset in self.offsets for j in range(3)):
            self.ffn.probe = self._probe

    @torch.no_grad()
    def after_step(self, step, optimizer):
        if self.ffn.probe is None:
            return []
        self.ffn.probe = None
        grads, utility = zip(*(self.pending[i] for i in range(len(self.routes))))
        g = F.normalize(torch.cat(grads), dim=1)
        self.grams.append(g @ g.T)
        self.salience.append(torch.cat(utility))
        self.pending.clear()
        if step not in self.schedule:
            return []
        op = self.schedule[step]
        ids = self.routes.flatten().tolist()
        grams = torch.stack(self.grams).cpu()
        salience = torch.stack(self.salience).mean(0).tolist()
        if len(grams) != 3*len(self.offsets) or not grams.isfinite().all():
            raise RuntimeError("incomplete or invalid probe window")
        self.grams.clear()
        self.salience.clear()
        if self.adaptive:
            if __package__:
                from .adaptive import decide
            else:
                from adaptive import decide
            windows = grams.reshape(3,3,len(ids),len(ids)).median(1).values
            choice, detail = decide(op, ids, self.capacity, self.routes.size(1),
                                    windows.tolist(), salience)
            if self.draw:
                if self.replay[step]:
                    a,b,moved,detail = select(op, ids, self.capacity, windows, salience, self.draw,
                                              ports=self.routes.size(1))
                    choice = a,b,moved
                else:
                    choice, detail = None, dict(reason="paired_skip")
            detail.update(window_ends=[step-offset for offset in self.offsets], candidate=op)
            if choice is None:
                return [dict(step=step, op="skip", moved=[], before=ids, after=ids,
                             capacity=self.capacity, active=len(set(ids)),
                             random=self.draw is not None, **detail)]
            a,b,moved = choice
        else:
            a, b, moved, detail = select(op, ids, self.capacity, grams, salience, self.draw)
        alpha = ids.count(a)/(ids.count(a)+ids.count(b))
        tensors = {}
        for name, p in zip(("up", "down"), self.params):
            tensors[name] = p
            for key, value in optimizer.state[p].items():
                if torch.is_tensor(value) and value.shape == p.shape:
                    tensors[name+"."+key] = value

        def norms():
            return torch.stack([t[[a,b]].float().flatten(1).norm(dim=1) for t in tensors.values()])

        prior = norms()
        for t in tensors.values():
            if op == "split":
                t[b].copy_(t[a])
            else:
                if op == "merge":
                    t[b].lerp_(t[a], alpha)
                t[a].zero_()
        after = [b if i in moved else k for i, k in enumerate(ids)]
        self.routes.copy_(self.routes.new_tensor(after).view_as(self.routes))
        return [dict(step=step, op=op, src=a, dst=b, moved=moved,
                     before=ids, after=after, capacity=self.capacity,
                     active=len(set(after)), random=self.draw is not None,
                     source_fraction=alpha if op != "prune" else 0.,
                     norms_before=dict(zip(tensors, prior.tolist())),
                     norms_after=dict(zip(tensors, norms().tolist())), **detail)]
