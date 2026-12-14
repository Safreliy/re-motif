import unittest
from .plan import select


class TestPlan(unittest.TestCase):
    def test_no_score_selection(self):
        jobs = []
        for order in (-1,0,1):
            for inner in ('identity','silu'):
                for position, task in enumerate([f'c{i}' for i in range(12,20)]+['c10all'],1):
                    jobs.append(dict(seed=0,k=20,order=order,inner=inner,phase='test',
                                     method='growth',mode='reset' if order==-1 else 'cum',
                                     pos=position if order!=-1 else 1,name='a/'+str(len(jobs)),task=task))
        panel = select(jobs)
        self.assertEqual(panel,select(jobs[::-1]))
        self.assertEqual(len(panel['jobs']),19)
        self.assertEqual(sum(j['task']=='c19' for j in panel['jobs']),4)
        self.assertEqual(sum(j['task']=='c10all' for j in panel['jobs']),1)
        with self.assertRaises(ValueError):
            select(jobs+jobs)
        with self.assertRaises(ValueError):
            select(jobs[:2])
