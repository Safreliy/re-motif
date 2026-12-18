"""Pure arithmetic for the XVII paired comparisons (no checkpoint access)."""
from math import exp, isfinite


def account(unique, widths, projected=0, local=0, *, d=1024, ctx=512, vocab=4096):
    """Counts in scalar elements. projected/local are model-wide modulation counts.

    All parameters participate. Embedding is also read densely as output.
    Expanded means logical per-use weights, not peak resident memory.
    """
    if not widths or any(type(n) is not int or n <= 0 for n in [*widths, d, ctx, vocab, unique]):
        raise ValueError("positive integer dimensions required")
    layers = len(widths)
    linear = 4*d*d*layers + d*vocab
    core = linear + d*(2*layers + 1)
    ffn = unique - core - projected - local
    expanded = 3*d*sum(widths)
    if not (0 < ffn <= expanded and projected >= 0 and local >= 0):
        raise ValueError("inconsistent FFN ledger")
    fwd = 2*(linear + expanded + projected) + 2*d*(ctx+1)*layers
    return dict(unique=unique, ffn_unique=ffn, ffn_expanded=expanded,
                projected=projected, local=local, active=unique-ffn+expanded,
                forward_flop=fwd, train_flop=3*fwd,
                fp32_bytes=4*unique, adam_moments_bytes=8*unique,
                within_1pct=abs(unique-73425920)*100 <= 73425920)


def interpolate(points, cap):
    """Sorted pairs of budget and dev NLL. Return the estimate AND its bracket."""
    if not points or not isfinite(cap) or any(
        not isfinite(x) or not isfinite(y) or x < 0 or y < 0 or
        (i and points[i-1][0] >= x) for i, (x, y) in enumerate(points)
    ):
        raise ValueError("invalid trajectory")
    for i, (x, y) in enumerate(points):
        if x == cap:
            return y, x, x
        if x > cap:
            if i:
                a, b = points[i-1]
                return b+(y-b)*(cap-a)/(x-a), a, x
            break
    raise ValueError("outside observed range")


def match(base, candidate):
    if not base or not candidate:
        raise ValueError("missing curve")
    cap = min(base[-1][0], candidate[-1][0])
    a, al, ah = interpolate(base, cap)
    b, bl, bh = interpolate(candidate, cap)
    return dict(cap=cap, base_nll=a, candidate_nll=b, base_lo=al, base_hi=ah,
                candidate_lo=bl, candidate_hi=bh, ppl_ratio=exp(b-a))


def interaction(base, base_mod, bank, bank_mod):
    if not all(isfinite(x) and x >= 0 for x in (base, base_mod, bank, bank_mod)):
        raise ValueError("invalid NLL")
    change = (bank_mod-bank)-(base_mod-base)
    return dict(base_delta=base_mod-base, bank_delta=bank_mod-bank,
                interaction=change, ratio_of_ratios=exp(change))
