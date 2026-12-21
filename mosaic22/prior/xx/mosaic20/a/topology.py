"""Ablate topology without changing parameter count or the minibatch RNG."""
import random
import torch


def double_swap(edges,home,seed):
    """Bipartite swaps keep every expert degree and every block usage count."""
    rng = random.Random(seed)
    rows = edges.tolist()
    e,s = edges.shape
    targets = [set(row) for row in rows]
    assert home<s and all(len(t)==s for t in targets)
    for _ in range(e*(s-home)*10):
        i,j = rng.sample(range(e),2)
        k,l = rng.randrange(home,s),rng.randrange(home,s)
        a,b = rows[i][k],rows[j][l]
        if b in targets[i] or a in targets[j]:
            continue
        targets[i].remove(a)
        targets[j].remove(b)
        targets[i].add(b)
        targets[j].add(a)
        rows[i][k],rows[j][l] = b,a
    return edges.new_tensor(rows)


def regular(edges,home,seed):
    """Random cyclic shifts; foreign block degrees differ by at most one."""
    rng = random.Random(seed)
    e,s = edges.shape
    perm = list(range(e))
    rng.shuffle(perm)
    shifts = rng.sample(range(1,e),e-1)
    columns = rng.sample(range(home),home)
    rows = edges.tolist()
    for t,i in enumerate(perm):
        for k in range(s-home):
            rows[i][home+k] = perm[(t+shifts[k//home])%e]*home+columns[k%home]
    return edges.new_tensor(rows)


@torch.no_grad()
def vary(bank,mode,seed):
    assert not hasattr(bank,'owners')
    home = len(bank.gate)//len(bank.idx)
    idx = bank.idx
    if mode=='swap05':
        idx.copy_(double_swap(idx,home,seed))
    elif mode=='regular05':
        idx.copy_(regular(idx,home,seed))
    else:
        assert mode=='top05'
    bank.coeff[:,home:] = .05
