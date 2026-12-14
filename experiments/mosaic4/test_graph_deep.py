"""Synthetic preflight for the secondary source-only growth-depth experiment."""
import json
from graph_deep_audit import project
import torch

import codec
import export
import graph
import graph_deep as deep
import graph_lineage
import scalar_reference


def run():
    torch.manual_seed(73)
    tasks = [(torch.randn(10,3,32,32),torch.arange(10)%5,
              torch.randn(5,3,32,32),torch.arange(5)) for _ in range(8)]
    x,y = torch.randn(20,3,32,32),torch.arange(20)%5
    checks = []
    common = {}
    for rounds in (2,4):
        for grow in (False,True):
            lib,w,history = deep.fit_source(tasks,13,'cpu',rounds=rounds,grow=grow,phase_steps=1,batch=2)
            assert [h['step'] for h in history]==([1,4] if rounds==2 else [1,2,3,4])
            assert sum(len(h['proposals']) for h in history)==32
            assert all(sum(p['accepted'] for p in h['proposals'])==8//rounds for h in history)
            for i,t in enumerate(lib[64:],64):
                assert lib[t['nodes'][0][0]]['gen']==t['gen']-1
                assert all(k<i for k,src in t['nodes'])
                assert len(graph.expand(lib,t)['nodes'])<=1+2*t['gen']
            late = []
            maxima = dict(calls=0,mac_patch=0,depth=0)
            for seed in range(128):
                g = deep.make_map(lib,seed)
                projected = project(lib,g,seed)
                assert common.setdefault(seed,projected)==projected
                flat = graph.expand(lib,g)
                # The expanded check includes every original RGB coordinate.
                graph.check(lib,flat,len(lib))
                stats = deep.check(lib,g)
                for key in maxima:
                    maxima[key] = max(maxima[key],stats[key])
                counts = graph_lineage.visits(lib,g)
                active = {gen for k,gen,level,parent in counts}
                if grow and rounds in active:
                    assert set(range(1,rounds+1))<=active
                    late.append(seed)
            if grow:
                assert 0<len(late)<128
            g,h,log = deep.adapt(lib,w,x,y,13)
            assert len(log['correct'])==32 and log['winner']==log['correct'].index(max(log['correct']))
            models = [g]+([deep.make_map(lib,late[0])] if grow else [])
            for candidate in models:
                ref = scalar_reference.run(lib,candidate,w.tolist(),x[0,:,:4,:4].flatten().tolist())
                p = graph.Program(lib,[candidate])
                torch.testing.assert_close(p.scalar(x[0,:,:4,:4].reshape(1,48),w)[0,0],
                                           torch.tensor(ref),atol=2e-5,rtol=2e-5)
                shared,task = export.encode(dict(lib=lib,w=w,map=candidate,head=h),'deep',range(5))
                obj = export.decode(shared,task,numpy=False)
                actual = graph.Program(obj['lib'],[obj['map']])(x,obj['w'])[0]
                pred = graph.predict(actual,obj['head'])
                expected = graph.predict(p(x,w)[0],h)
                assert torch.equal(pred,expected)
                assert codec.cost(shared,task)['n1']==8*(len(shared)+len(task))
                assert not torch.equal(actual,p(x.flip(1),w)[0])
            checks.append(dict(rounds=rounds,grow=grow,maps=128,with_last=len(late),
                               maxima=maxima,checked_replays=len(models),
                               short=sum(a[0] for a in common.values())))
    return checks


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(),indent=2))

