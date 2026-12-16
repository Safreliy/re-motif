import json
import math
from pathlib import Path
import tempfile
import unittest

if __package__:
    from .diagnostics import full_probe, probe_plan, MAIN
    from .test_cohort import sample
    from .report import table
else:
    from diagnostics import full_probe, probe_plan, MAIN
    from test_cohort import sample
    from report import table


class BProbes(unittest.TestCase):
    def test_all_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {}
            for seed in MAIN:
                run = sample('hetero',seed,.0015,3)
                run['docs'] = [dict(id=i,n_tokens=10,nll_sum=30.) for i in range(60)]
                data[f'b_mixed_{seed}'] = run
                rows = []
                for op,ids in probe_plan():
                    delta = 0 if op in ('base','restored') else math.log1p(.05)
                    docs = [dict(d,nll_sum=d['nll_sum']+delta*10) for d in run['docs']]
                    rows.append(dict(op=op,ids=ids,docs=docs,n_tokens=600,nll_sum=600*(3+delta),
                                     ppl=math.exp(3+delta),delta_nats=delta,
                                     ppl_change_pct=100*math.expm1(delta)))
                record = dict(checkpoint_sha256='f'*64,config=run['config'],data_sha256=run['data'],rows=rows,docs=0,
                              step=4096,probe_version=2,split='dev')
                path = root/f'b_probe_{seed}.json'
                path.write_text(json.dumps(record))
            html = full_probe(root,data,table,None)
            self.assertEqual(html.count('<td>6/6</td>'),14)
            self.assertEqual(html.count('[+5.00, +5.00]'),28)
            rows[1]['ids'] = [4]
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'B interventions'):
                full_probe(root,data,table,None)
