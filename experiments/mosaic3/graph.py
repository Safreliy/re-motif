"""Hard-graph measurements. No intervention has access to query labels before scoring."""
import numpy as np
import torch


def usage(ids):
    labels, counts = np.unique(ids, return_counts=True)
    if not len(labels):
        return dict(types=0, entropy=0., top_share=0., repeated=0)
    p = counts/counts.sum()
    return dict(types=len(labels), entropy=float(-(p*np.log2(p)).sum()),
                top_share=float(p.max()), repeated=int((counts > 1).sum()))


@torch.no_grad()
def diagnostics(model):
    """Reachability through nonzero coefficients, ignoring cancellation and saturation."""
    w, l = model.W, model.L
    static = model.compile_hard()
    a, b, head = [(t != 0).cpu().numpy() for t in (static.a, static.b, static.head)]
    routes = model.route_logits.argmax(-1).cpu().numpy()
    initial = model.initial_routes.cpu().numpy()
    src = model.sources[..., 1:].cpu().numpy()
    if not model.free:
        ids = model.addr_logits.argmax(-1).cpu().numpy()
        rows = model.library()["defs"].cpu().numpy()[ids] if model.hier else ids
    stats = []
    for t, r in enumerate(routes):
        # Trace from the classifier, then intersect with forward paths.
        live = head[t].any(1)
        back = []
        for j in reversed(range(l)):
            hidden = b[t, j][:, live].any(1)
            live = a[t, j][:, hidden].any(1)
            back.append(hidden)
        reach = np.ones(w, dtype=bool)
        placements = []
        for j, h in enumerate(reversed(back)):
            hidden = a[t, j][reach].any(0)
            reach = b[t, j][hidden].any(0)
            placements.append((h & hidden).reshape(w, 2).any(1))
        mask = np.stack(placements)
        second = np.take_along_axis(src, r[..., None], axis=-1)[..., 0]
        dist = np.abs(second - np.arange(w))
        circ = np.minimum(dist, w - dist)
        hist = np.bincount(r.ravel(), minlength=4)
        out = dict(live_inputs=int(live.sum()), live_outputs=int(reach.sum()),
                   live_placements=int(mask.sum()), live_classes=int(head[t][reach].any(0).sum()),
                   route_changed=float((r != initial[t]).mean()), bridge=float((r >= 2).mean()),
                   distance=float(circ.mean()), route_hist=hist.tolist(),
                   route_entropy=usage(r)["entropy"],
                   secondary_coverage=float(np.mean([len(np.unique(x))/w for x in second])))
        if not model.free:
            out["row"] = usage(rows[t][mask])
            if model.hier:
                macro = ids[t]
                out["macro"] = usage(macro[mask])
                out["macro"]["across_layers"] = int(sum(
                    np.any((macro == k) & mask, axis=1).sum() >= 2 for k in np.unique(macro)))
        stats.append(out)
    return stats


@torch.no_grad()
def ablations(model, x, y, seed=173, swap=None):
    """Return paired hard-accuracy losses in percentage points, one dictionary per task.

    The top-macro ablation deletes all placements of its ID. The matched control
    preserves the number deleted in each layer. Both keep original normalization.
    """
    t, l, w = model.T, model.L, model.W
    gen = torch.Generator().manual_seed(seed)
    device = model.head.device
    static = model.compile_hard()

    def score(logits):
        return (logits.argmax(-1) == y).sum(-1)

    base = score(static(x))
    fields = {}

    def record(name, logits):
        fields[name] = (base - score(logits)) * (100./y.size(1))

    if model.route == "learned":
        before = model.route_logits.clone()
        r = before.argmax(-1)
        order = torch.rand(t, l, w, generator=gen).argsort(-1).to(device)
        routes = dict(fixed=torch.zeros_like(r), initial=model.initial_routes,
                      shuffle=r.gather(-1, order))
        if t > 1:
            routes["exchange"] = r.roll(1, 0) if swap is None else r[swap]
        try:
            for name, rid in routes.items():
                model.route_logits.zero_().scatter_(-1, rid[..., None], 1.)
                record(name+"_pp", model(x, selection="hard"))
        finally:
            model.route_logits.copy_(before)

    if model.hier:
        ids = model.addr_logits.argmax(-1)
        counts = torch.zeros(t, model.M, device=device, dtype=torch.long)
        counts.scatter_add_(1, ids.flatten(1), torch.ones_like(ids.flatten(1)))
        freq, top = counts.max(-1)
        fields.update(top_count=freq, top_id=top)
        mask = ids == top[:, None, None]
        ranks = torch.rand(t, l, w, generator=gen).argsort(-1).to(device)
        random = ranks < mask.sum(-1, keepdim=True)
        original = static.b
        for name, remove in (("top_pp", mask), ("matched_pp", random)):
            static.b = original.masked_fill(remove.repeat_interleave(2, dim=-1)[..., None], 0.)
            record(name, static(x))
    lists = {key: val.tolist() for key, val in fields.items()}
    return [{key: val[i] for key, val in lists.items()} for i in range(t)]
