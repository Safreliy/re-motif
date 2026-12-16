import unittest
from hashlib import sha256
import json
if __package__:
    from .state import restored, routing, route_pairs, balanced_history
    from .test_paired import journal, load
else:
    from state import restored, routing, route_pairs, balanced_history
    from test_paired import journal, load


class State(unittest.TestCase):
    def test_saved(self):
        rows = journal(101)
        run = load(rows)
        cfg = json.dumps(run['config'],sort_keys=True,separators=(',',':')).encode()
        row = dict(config=run['config'],config_sha256=sha256(cfg).hexdigest(),
                   checkpoint_sha256='b'*64,seed=101,step=4,tokens=64,train_s=10,
                   dev_before=run['ppl'],dev_after=run['ppl'],restored=rows[2],
                   max_doc_delta_nll=0,exact=True)
        self.assertEqual(restored(row,run),0)
        row['restored']['docs'][0]['nll_sum']+=1
        row['restored']['docs'][1]['nll_sum']-=1
        with self.assertRaises(ValueError):
            restored(row,run)

    def test_routes(self):
        routes = [[0,2,3],[4,6,7]]*3
        candidates = [[0,1,2,3],[4,5,6,7]]*3
        g = dict(steps=512,routes=routes,candidates=candidates,mode='slow',
                 warmup=64,freeze=2048,interval=128,switches=[0]*6,
                 live_calls=[3,0,3,3]*2,unused=2,train_calls=[1536,0,1536,1536]*2)
        start = dict(graph=g)
        end = dict(graph=g,routes=routes,step=512)
        self.assertEqual(routing(start,end)[:2],[4,0])
        g['switches'][2]=1
        with self.assertRaisesRegex(ValueError,'C switches'):
            routing(start,end)
        g['switches'][2]=0
        g['train_calls'][0] -= 128
        g['train_calls'][1] += 128
        with self.assertRaisesRegex(ValueError,'impossible switch history'):
            routing(start,end)
        g['switches'][0] = 2
        self.assertEqual(routing(start,end)[:2],[4,2])
        g['train_calls'][0] += 1
        g['train_calls'][1] -= 1
        with self.assertRaisesRegex(ValueError,'impossible switch history'):
            routing(start,end)
        g['train_calls'][2]-=1
        with self.assertRaisesRegex(ValueError,'C call budget'):
            routing(start,end)

    def test_pair(self):
        def run(ppl):
            return dict(seed=101,wall=0,seq=256,config=dict(lr=.0015),data='dev',
                        docs=[dict(id=0,n_tokens=100)],
                        curve=[dict(step=s,tokens=s*8192,ppl=ppl) for s in (1024,2048,3072,4096)])
        data = dict(c_slow_101=run(51),c_fixed_101=run(50))
        graphs = dict(c_slow_101=dict(mode='slow',live_calls=[3,0,3,3,1,2,3,3],switches=[1]*6),
                      c_fixed_101=dict(mode='fixed'))
        report = route_pairs(data, graphs, lambda header,rows:str(rows))
        self.assertIn("[101, 6, 7, '1'",report)
        self.assertEqual(report.count('+2.000'),4)
        graphs['c_slow_101'].update(candidates=[[0,1,2,3]]*6,routes=[[0,2,3]]*6)
        graphs['wall_c_slow_101'] = dict(graphs['c_slow_101'],routes=[[1,2,3]]*2+[[0,2,3]]*4)
        report = route_pairs(data,graphs,lambda header,rows:str(rows))
        self.assertIn("[101, 6, 7, '1', 2,",report)
        data['c_fixed_101']['curve'].pop()
        with self.assertRaisesRegex(ValueError,'paired schedule'):
            route_pairs(data, graphs, str)


class Balanced(unittest.TestCase):
    def test_history(self):
        from itertools import product
        for steps in range(5):
            valid = set()
            for path in product(range(3),repeat=steps):
                route = (1,)+path
                counts = tuple(sum((a==i)!=(b==i) for a,b in zip(route,route[1:]))
                               for i in range(3))
                valid.add((counts,route[-1]))
            for counts in product(range(steps+1),repeat=3):
                for end in range(3):
                    if (counts,end) in valid:
                        balanced_history(counts,1,end,steps)
                    else:
                        with self.assertRaises(ValueError):
                            balanced_history(counts,1,end,steps)
