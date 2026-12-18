import math
import unittest
from .pair_inference import compare


class TestPair(unittest.TestCase):
    def test_complete(self):
        ref = dict(id=300000,domain='docs',token_sha256='a'*64)
        run = [dict(event='start',args=dict(depth=40)),
               dict(ref,event='dev',corpus='pilot',targets=2,nll=4,correct=0),
               dict(event='total',corpus='pilot',targets=2,nll=4,accuracy=0,ppl=math.exp(2))]
        teach = dict(rows=[dict(ref,metrics={'teacher':dict(targets=2,nll=2,correct=1)})],
                     summary={'teacher':dict(targets=2,accuracy=.5,ppl=math.e)})
        self.assertAlmostEqual(compare(teach,run)['pilot']['point']['growth_pct'],100*(math.e-1))
        self.assertEqual(compare(teach,run)['pilot']['point']['token_drop_pp'],50.)
        for broken in (run[:-1],run+run,[run[0],dict(run[1],token_sha256='b'*64),run[2]]):
            with self.assertRaises(ValueError):
                compare(teach,broken)

    def test_sql_clusters(self):
        from .pair_sql import paired_sql
        tasks = [dict(id=i,db_sha256=str(i//2),prompt_sha256=str(i),token_sha256=str(i),gold=0)
                 for i in range(4)]
        teacher = dict(rows=[dict(t,pred=0,correct=1,nll=.1) for t in tasks],accuracy=1.)
        student = dict(rows=[dict(t,pred=i%2,correct=1-i%2,nll=.2) for i,t in enumerate(tasks)],accuracy=.5)
        stats = paired_sql(dict(tasks=tasks),teacher,student,100)
        self.assertEqual(stats['drop_ci95'],[50.,50.])
        student['rows'][0]['prompt_sha256']='mismatch'
        with self.assertRaises(ValueError):
            paired_sql(dict(tasks=tasks),teacher,student,100)
