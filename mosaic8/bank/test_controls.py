"""Verify shuffle invariants, physical donor addresses and family-level sensitivity."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import random
import unittest

import numpy as np

from .challenge_audit import leave_one_out
from .check_switch import contrast
from .domain import control
from .switch import SEEDS


class TestControls(unittest.TestCase):
    def test_permuted_ranks(self):
        fixed = dict(routes=[[0,1,2,3,0,1,2,3]],
                     selected=[4,5,6,7],
                     candidates=[[0,1,2,3],[1,2,3,0],[2,3,0,1],[3,0,1,2]])
        learned = dict(routes=[[0,1,2,3,0,2,0,2]])
        for seed in SEEDS:
            mixed = control(fixed,learned,'shuffle',seed)[0]
            self.assertEqual(mixed[:5],[0,1,2,3,0])
            ranks = [c.index(mixed[i]) for c,i in zip(fixed['candidates'],fixed['selected'])]
            self.assertEqual(Counter(ranks),Counter([0,1,2,3]))
            self.assertTrue(all(ranks[1:]))
            self.assertEqual(mixed,control(fixed,learned,'shuffle',seed)[0])

    def test_drop_entire_family(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for s in SEEDS:
                for role in ('own','foreign'):
                    rows = [dict(id=str(i),family=fam,lang='en',ndcg10=float(role=='own' and i<2),
                                 recall50=1.) for i,fam in enumerate(['a','a','b','c'])]
                    random.Random(s).shuffle(rows)
                    (root/f'{role}_{s}.pg.jsonl').write_text(
                        '\n'.join(map(json.dumps,rows)),encoding='utf8')
            audit = leave_one_out(root,'own_{seed}','foreign_{seed}')
            result = contrast(root,'pg','own_{seed}','foreign_{seed}',language='en')
            self.assertEqual(audit['ndcg10']['omitting_family'],{'a':0.,'b':2/3,'c':2/3})
            self.assertEqual(audit['ndcg10']['mean'],.5)
            self.assertEqual(result['n_units'],3)
            self.assertEqual(audit['ndcg10']['affected_families'],1)
            self.assertEqual(result['ndcg10']['delta'],.5)
            np.testing.assert_allclose(result['recall50']['ci'],[0.,0.])


if __name__=='__main__':
    unittest.main()
