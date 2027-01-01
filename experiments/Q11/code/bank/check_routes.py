"""Verify exact split continuity, address movement and shared versus cloned gradients."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pilot'))
import run as b

t = b.torch
t.set_num_threads(2)
t.manual_seed(33)
b.m.layout(256)
for arm in ('live','clone'):
    bank = b.Routed(arm,1,1)
    adam = t.optim.AdamW(bank.parameters(),lr=1e-4)
    initial = bank.snapshot()[0]
    old = bank()
    assert t.equal(old, b.m.Bank.forward(bank))
    bank(True).sum().backward()
    adam.step()
    bank.update(1,.20,adam)
    assert bank.route.sum()==256 and (bank.snapshot()[0]!=initial).any()
    adam.zero_grad(set_to_none=True)
    # Distinct even and odd upstream probes. One shared physical parameter
    # should receive both, whereas a clone must only see the odd probe.
    effective = bank.tables()
    probe = t.ones_like(effective)
    probe[1::2] *= 2
    (effective*probe).sum().backward()
    route = bank.route.clone()
    assert (bank.book.grad[1::2][route]==0).all()
    assert (bank.book.grad[::2][route]==(3 if arm=='live' else 1)).all()
    if arm=='clone':
        assert (bank.copy.grad[route]==2).all()
    assert bank.logit.grad.abs().sum()>0
    # Force a learned split to exercise the discontinuous decision boundary.
    with t.no_grad():
        bank.logit.fill_(-1.)
    adam.zero_grad(set_to_none=True)
    before = bank(True)
    before.sum().backward()
    bank.update(2,.25,adam)
    assert not bank.route.any() and bank.events[-1]['learned']==256
    assert t.equal(before, bank())
    for k in ('exp_avg','exp_avg_sq'):
        assert (adam.state[bank.book][k][1::2][route]==0).all()
    # Return to sharing, then force two consecutive conflicts. The donor and
    # local contributions differ, yet the protective split must be continuous.
    with t.no_grad():
        bank.logit.fill_(1.)
    adam.zero_grad(set_to_none=True)
    bank(True).sum().backward()
    bank.update(3,.30,adam)
    assert t.equal(bank.route,route)
    with t.no_grad():
        bank.book[1::2].add_(1.)
    for step in (4,5):
        adam.zero_grad(set_to_none=True)
        w = bank(True)
        w.sum().backward()
        bank.update(step,.15+.05*step,adam)
        assert t.equal(w,bank())
        assert bank.events[-1]['forced']==(0 if step==4 else 256)
    assert not bank.eligible.any()
    print(arm, 'exact split, rollback and gradient provenance OK')
