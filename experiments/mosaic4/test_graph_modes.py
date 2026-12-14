"""Wiring, reachability and multi-depth use in expanded search families."""
import json
import unittest

import torch
import graph
import graph_audit
import graph_modes
import library
import search


def generate(mode):
    lib,w = library.base(0)
    staged = []
    for generation in (1,2):
        donors = [library.make_map(lib,i,mode) for i in range(8)]
        proposals = library.propose(lib,donors,generation,20,16)
        n = len(lib)
        lib.extend(p['type'] for p in proposals[:4])
        graph.validate(lib,w)
        for i in range(4):
            g = graph_modes.make_map(lib,i,mode,forced=n+i)
            assert sum(k==n+i for k,_ in g['nodes'])>0
            graph.expand(lib,g)
        staged.append(g)
    return lib,w,staged


def signature(g):
    # A placement ID may change, but its external wiring must be invariant.
    return tuple(tuple(src) for k,src in g['nodes']),tuple(g['out'])


class ModeTest(unittest.TestCase):
    def test_wiring(self):
        for mode in ('spatial','mesh'):
            lib,w,history = generate(mode)
            static,_ = library.base(0)
            random,rw = library.randomize(lib,w,3)
            for fixed in (False,True):
                family = mode+('_fixed' if fixed else '')
                groups,outputs,levels = set(),set(),set()
                for i in range(128):
                    g = library.make_map(lib,i,family)
                    graph.expand(lib,g)
                    graph.expand(random,g)
                    base = library.make_map(static,i,family)
                    graph.expand(static,base)
                    topology,out = signature(g)
                    groups.add(topology)
                    outputs.add(out)
                    metrics,_,usage = graph_audit.details(lib,g)
                    self.assertGreater(metrics['multilevel_ids'],0)
                    self.assertGreater(metrics['shared_ports'],0)
                    levels.update(d for calls in usage.values() for d in calls)
                self.assertEqual(len(groups),1 if fixed else 128)
                self.assertEqual(len(outputs),1 if fixed else 128)
                self.assertGreater(len(levels),1)
                print(family,'wirings',len(groups),'output bindings',len(outputs),'starts',sorted(levels))

    def test_dag_budget(self):
        import codec
        base,w = library.base(2)
        # Include the most expensive mutation: duplicate a first-generation
        # fork, merge it, then invoke the result repeatedly at random depths.
        lib = base.copy()
        for generation in [1,2]:
            donors = [graph_modes.make_map(lib,i,'dag',source=True) for i in range(8)]
            pool = library.propose(lib,donors,generation,7,16,general=True)
            for i,p in enumerate(pool):
                full = lib+[p['type']]
                g = graph_modes.make_map(full,i,'dag',forced=len(lib),source=True)
                self.assertTrue(any(k==len(lib) for k,_ in g['nodes']))
                details = graph_audit.details(full,g)[0]
                self.assertLessEqual(details['calls'],48)
                self.assertLessEqual(details['depth'],12)
                self.assertLessEqual(details['mac_patch'],1024)
            lib.append(pool[3]['type'])
        mx = [0,0,0]
        diversity = set()
        starts = set()
        cases = 0
        for s in range(5):
            for r in range(3):
                for t in (10,11):
                    for i in range(32):
                        seed = (100000*s+1000*r+t)*1009+i
                        for bank in (base,lib):
                            g = library.make_map(bank,seed,'dag')
                            replay = codec.unpack(codec.pack(g))
                            self.assertEqual(replay,g)
                            d,_,where = graph_audit.details(bank,replay)
                            for j,(name,limit) in enumerate(zip(('calls','depth','mac_patch'),(48,12,1024))):
                                self.assertLessEqual(d[name],limit)
                                mx[j] = max(mx[j],d[name])
                            diversity.add(signature(g))
                            starts.update(k for locs in where.values() for k in locs)
                            cases += 1
        print('dag round trips',cases,'distinct wiring',len(diversity),'maxima',mx,'starts',sorted(starts))
        self.assertGreater(len(starts),2)
        self.assertGreater(len(diversity),950)

    def test_source(self):
        torch.manual_seed(7)
        x,y = torch.randn(20,3,32,32),torch.arange(20)%5
        tasks = [(x,y,x.flip(0),y.flip(0))]*2
        for mode in ('spatial','mesh','dag'):
            lib,w,history = search.fit_source(tasks,0,'cpu',steps=6,batch=8,population=8,mode=mode)
            self.assertTrue(torch.isfinite(w).all())
            for round_ in history:
                proposals = round_['proposals']
                self.assertTrue(all(p['placements']>0 for p in proposals))
                self.assertTrue(all(lib[p['type']['nodes'][0][0]]['gen']==round_['generation']-1
                                    for p in proposals))
                self.assertEqual(sum(p['accepted'] for p in proposals),4)
            g,h,_ = search.adapt(lib,w,x,y,5,0,mode=mode,candidates=4)
            self.assertTrue(torch.isfinite(h).all())
            if mode!='dag':
                self.assertGreater(graph_audit.details(lib,g)[0]['multilevel_ids'],0)


def examples():
    result = {}
    for mode in ('spatial','mesh'):
        lib,w,stages = generate(mode)
        g = library.make_map(lib,10,mode)
        summary,arities,locations = graph_audit.details(lib,g)
        result[mode] = dict(synthetic=True,base_seed=0,types=lib[64:],map=g,
                            metrics=summary,arities=arities,starts=locations)
    return result


if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    if '--examples' in sys.argv:
        print(json.dumps(examples(),sort_keys=True,separators=(',',':')))
    else:
        unittest.main(verbosity=2)

