import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .test_cohort import sample, dataset, MAIN
    from .report import table, group_tables, extra_wall, reserve_pairs
else:
    from test_cohort import sample, dataset, MAIN
    from report import table, group_tables, extra_wall, reserve_pairs


class Extras(unittest.TestCase):
    def test_order(self):
        data = dataset()
        starts = []
        for i,seed in enumerate(MAIN):
            names = [f'wall_c_slow_{seed}',f'extra_wall_c_fixed_{seed}']
            for j,name in enumerate(names):
                data[name] = sample(('c_slow','c_fixed')[j],seed,.0015,3+j*.01,48)
            starts.extend(names[::(-1)**i])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'events.jsonl'
            path.write_text('\n'.join(json.dumps([i,'start',n]) for i,n in enumerate(starts)))
            html = extra_wall(Path(tmp),data,table)
            self.assertIn('шести парам',html)
            self.assertNotIn('отклонение',html)
            self.assertNotIn('c_fixed',group_tables(data))
            data['c_slow_101'] = sample('c_slow',101,.0015,3.01)
            data['c_fixed_101'] = sample('c_fixed',101,.0015,3)
            self.assertIn('<td>-0.995</td><td>+1.005</td>',extra_wall(Path(tmp),data,table))
            data['c_fixed_101']['config']['lr'] = .003
            with self.assertRaisesRegex(ValueError,'cross-budget identity'):
                extra_wall(Path(tmp),data,table)
            data['c_fixed_101']['config']['lr'] = .0015
            starts.reverse()
            path.write_text('\n'.join(json.dumps([i,'start',n]) for i,n in enumerate(starts)))
            self.assertEqual(extra_wall(Path(tmp),data,table).count('отклонение'),6)

    def test_reserve(self):
        data = {}
        for seed in MAIN:
            for model in ('c_fixed','b_mixed'):
                r = sample(model,seed,.0015,4.)
                r['config']['model']['options'] = {}
                data[f'{model}_{seed}'] = r
        self.assertEqual(reserve_pairs(data,table),'')
        for seed in MAIN:
            for name,model,changes in [('c_balanced','c_fixed',dict(mode='balanced')),
                                       ('c_replay','c_fixed',dict(replay223=True)),
                                       ('b_aligned','b_mixed',dict(align_channels=True))]:
                r = sample(model,seed,.0015,3.99 if name!='c_replay' else 4.)
                r['config']['model']['options'] = changes
                r['config']['save'] = False
                data[f'extra_{name}_{seed}'] = r
        html = reserve_pairs(data,table)
        self.assertIn('[-1.00, -1.00]',html)
        self.assertEqual(html.count('<tr>'),5)
        del data['extra_c_replay_163']
        self.assertEqual(reserve_pairs(data,table).count('<td>—</td>'),2)
        data['extra_b_aligned_113']['config']['lr'] = .003
        with self.assertRaisesRegex(ValueError,'reserve settings'):
            reserve_pairs(data,table)
