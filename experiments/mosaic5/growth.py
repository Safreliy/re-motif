"""Holdout-controlled edits to the shared source library. All decisions use hard maps."""
import copy

import torch
from torch.nn import functional as F

from model import BASE, GROUPS, LIMIT

IDENTITY = list(range(9))


def wiring(k):
    """Rotate/reflect, or translate with clipping, an ordered 3x3 input."""
    ports = torch.arange(9).reshape(3, 3)
    if k % 3 == 0:
        ports = ports[:, [1, 2, 2]]
    elif k % 3 == 1:
        ports = ports.flip(1)
    return ports.rot90(1 + k // 3 % 3).flatten().tolist()


def mutate(a, b, k, outputs):
    sign = -1 if k % 2 else 1
    first = [[a, IDENTITY, 1.0], [b, wiring(k), sign * (0.25 if k % 4 < 2 else 0.5)]]
    second = [[a, IDENTITY, 1.0], [b, wiring(k + 1), -sign * 0.5]]
    return [first, second][:outputs]


def proposal_bits(defs):
    # Fixed-width proxy: one/two outputs; two branches per output.
    # 5-bit child port, 9 ordered positions x 4 bits, 3-bit signed coefficient.
    return sum(1 + sum(44 * len(o) for o in d) for d in defs)


def hard_ids(m):
    return m.routes[..., :len(m.expansion)].detach().argmax(-1)


@torch.no_grad()
def drop_growth(m):
    """Remove all composites after transfer and before a fresh support adaptation.

    The first child of each output is its unshifted donor, including for a
    jointly admitted ancestor. Keep all primitive IDs and the bank unchanged.
    """
    if m.tasks != 1:
        raise ValueError("call transfer first")
    parents = list(range(BASE))
    for definition in m.defs:
        parents.extend([parents[output[0][0]] for output in definition])
    ids = torch.tensor(parents, device=m.routes.device)[hard_ids(m)]
    m.set_defs([])
    m.routes.zero_().scatter_(-1, ids.unsqueeze(-1), 1.)
    return m


def _linked_pairs(m, ids):
    """Histogram of pairs on strong edges, from parent channel to next level.

    For each downstream vertex follow the largest channel coefficient within
    each input group. All four upstream ports are donors on that path.
    """
    t = m.tasks
    width = m.width
    x = ids.view(t, -1, width, GROUPS)
    mix = m.bank.mix.detach().abs().cpu()[1:].reshape(-1, width, GROUPS, width // GROUPS)
    source = mix.argmax(-1) + torch.arange(GROUPS) * (width // GROUPS)
    prev = x[:, :-1][:, torch.arange(source.shape[0])[:, None, None], source]
    downstream = x[:, 1:].unsqueeze(-1)
    counts = torch.bincount((downstream * LIMIT + prev).flatten(), minlength=LIMIT**2)
    return counts.reshape(LIMIT, LIMIT)


@torch.no_grad()
def grow(m, x_hold, y_hold, generation=1, proposals=12, keep=3,
         mode="frequency", price=1e-6, batch=512, audit=True, trunk=False,
         placement="all", guide=None, placement_seed=1905, independent=False):
    """Mutate source model in place, returning the full JSON-serializable trial log.

    Use tasks x examples x C x H x W when tasks>1, otherwise NCHW. Batch
    bounds the total number of images per forward. No optimizer state is needed.
    """
    if generation not in (1, 2) or mode not in ("frequency", "removal", "random"):
        raise ValueError("unknown generation or donor rule")
    if m.frozen or not (1 <= keep <= proposals and keep <= 3):
        raise ValueError("expected trainable source model and 1..3 rounds")
    training = m.training
    m.eval()
    axis = int(m.tasks > 1)
    xs = x_hold.split(max(1, batch // m.tasks), dim=axis)

    def evaluate():
        logits = torch.cat([m(x, hard=True) for x in xs], dim=axis).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y_hold.reshape(-1))
        acc = (logits.argmax(-1) == y_hold).float().mean()
        return dict(ce=ce.item(), acc=acc.item())

    initial = evaluate()
    log = dict(generation=generation, mode=mode, price=price, growth=m.growth,
               before=initial, trials=[], removals=[], accepted=[])
    if trunk:
        log["trunk"] = True
    gradient = None
    if generation == 2 and (guide is not None or placement != "all"):
        from growth_placement import derivatives, choose
        if guide is None:
            raise ValueError("placement requires source fit guide")
        gradient = derivatives(m, *guide)
        log.update(placement=placement, placement_seed=placement_seed,
                   guide_images=guide[1].numel(), independent=independent)
    base_ids = hard_ids(m).cpu()
    counts = torch.bincount(base_ids.flatten(), minlength=LIMIT)
    strength = counts[:BASE].float()
    if audit or mode == "removal":
        # Replace a whole deployed port by its closest other base port.
        coeff = F.normalize((m.expansion[:BASE] @ m.bank.taps.flatten()).float(), dim=-1)
        near = (coeff @ coeff.T).fill_diagonal_(-2).argmax(-1).tolist()
        saved = m.routes.clone()
        for a, b in enumerate(near):
            mask = (base_ids == a).to(m.routes.device)
            m.routes[..., b][mask] = saved.amax(-1)[mask] + 1
            score = evaluate()
            m.routes.copy_(saved)
            damage = score["ce"] - initial["ce"]
            if mode == "removal":
                strength[a] = damage
            log["removals"].append(dict(port=a, substitute=b, delta=damage, **score))
    donors = strength.argsort(descending=True, stable=True).tolist()
    if mode == "random":
        donors = torch.randperm(BASE, generator=torch.Generator().manual_seed(187 + generation)).tolist()
    donors = [a for a in donors if counts[a].item()]
    if not donors:
        raise ValueError("no base donors")
    pairs = _linked_pairs(m, base_ids)
    # Generation two consumes only generation-one children. If none survived,
    # submit a parent and its descendant together, charging both descriptions.
    generation_one = list(range(BASE, len(m.expansion))) if generation == 2 else []
    log["gen1_available"] = generation_one
    score = initial
    for stage in range(keep):
        original_defs = copy.deepcopy(m.defs)
        original_routes = m.routes.clone()
        ids = hard_ids(m).cpu()
        n = len(m.expansion)
        active_children = [p for p in generation_one if (ids == p).any()]
        active_children.sort(key=lambda p: -int((ids == p).sum()))
        best = None
        for j in range(stage * proposals // keep, (stage + 1) * proposals // keep):
            a = donors[(stage + j // 2) % len(donors)]
            use_trunk = trunk and m.growth and generation == 2
            if use_trunk and active_children:
                a = active_children[(j // 2) % len(active_children)]
            linked = pairs[a].argsort(descending=True, stable=True).tolist()
            linked = [b for b in linked if b < BASE and b != a and pairs[a, b] > 0]
            b = linked[(j // 2) % len(linked)] if linked else (a + 1) % BASE
            new = []
            if m.growth:
                child = b
                if use_trunk:
                    # Mutate an existing composite in its own deployed slots.
                    # If no child has slots, charge a fresh parent jointly.
                    first = a
                    if not active_children:
                        new.append(mutate(a, b, j + 3, 1))
                        first = n
                    new.append(mutate(first, b, j, 1 + (j // 2) % 2))
                elif generation == 2:
                    if generation_one:
                        child = generation_one[(j // 2) % len(generation_one)]
                    else:
                        new.append(mutate(b, a, j + 3, 1))
                        child = n
                if not use_trunk:
                    new.append(mutate(a, child, j, 1 + (j // 2) % 2))
            start = n + sum(map(len, new[:-1])) if m.growth else b
            ports = len(new[-1]) if m.growth else 1
            if start + ports > LIMIT:
                raise ValueError("increase port budget")
            patch = ids == a
            # Both spatial scales and tasks may use the same new component.
            rank = torch.arange(ids.numel()).view_as(ids)
            if j % 4 >= 2:
                patch &= (rank // GROUPS) % 2 == stage % 2
            replacements = start + (rank // GROUPS + rank) % ports
            m.set_defs(original_defs + new)
            placement_detail = {}
            if gradient is not None:
                patch, placement_detail = choose(placement, gradient, m, ids, patch, replacements,
                                                 j, placement_seed)
            changed = torch.where(patch, replacements, ids)
            m.routes.copy_(original_routes)
            # A dormant zero logit could beat all negative old scores elsewhere.
            # Keep the new choices below the deployed port outside the edit.
            if new:
                old_max = original_routes[..., :n].amax(-1, keepdim=True)
                m.routes[..., n:len(m.expansion)].clamp_max_(old_max - 0.25)
            target = changed.to(m.routes.device)
            margin = original_routes.amax(-1, keepdim=True) + 0.5
            m.routes.scatter_(-1, target.unsqueeze(-1), torch.where(
                patch.to(m.routes.device).unsqueeze(-1), margin,
                original_routes.gather(-1, target.unsqueeze(-1))))
            actual_ids = hard_ids(m).cpu()
            if not torch.equal(actual_ids, changed):
                raise RuntimeError("unexpected port edits")
            result = evaluate()
            cost = proposal_bits(new)
            gain = score["ce"] - result["ce"] - price * cost
            trial = dict(index=j, stage=stage, from_port=a, linked_port=b,
                         pair_count=pairs[a, b].item(), start=start,
                         replacements=(actual_ids != ids).sum().item(), defs=new, bits=cost,
                         gain=gain, previous=score, accepted=False, **result, **placement_detail)
            log["trials"].append(trial)
            if gain > 0 and (best is None or gain > best[0]):
                best = gain, m.routes.clone(), new, trial, result
        if best is not None and not independent:
            gain, routes, new, trial, score = best
            trial["accepted"] = True
            log["accepted"].append(trial["index"])
            m.set_defs(original_defs + new)
            m.routes.copy_(routes)
        else:
            m.set_defs(original_defs)
            m.routes.copy_(original_routes)
    log.update(after=score, definitions=m.defs,
               uses=torch.bincount(hard_ids(m).flatten(), minlength=len(m.expansion)).tolist())
    m.train(training)
    return log
