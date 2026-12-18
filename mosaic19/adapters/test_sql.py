import unittest
import torch
from .sql import build,evaluate,summarize


class TestSQL(unittest.TestCase):
    def test_tasks(self):
        rows = [dict(id=i,split='dev',domain='sql',db_id=str(i%10),question=f'Maximum x in table t{i}?',
                     query=f'SELECT max ( x ) FROM t{i}') for i in range(36)]
        encode = lambda s:[ord(w[-1]) for w in s.split()]
        tasks = build(rows,encode)
        self.assertEqual(tasks,build(rows[::-1],encode))
        self.assertEqual([sum(d['gold']==i for d in tasks) for i in range(4)],[6]*4)
        z = torch.zeros(24,128)
        for i,d in enumerate(tasks):
            z[i,d['choices'][d['gold']]]=2
        self.assertEqual(evaluate(tasks,{'t':z})['t']['correct'],24)
        self.assertEqual(summarize(tasks,[[0]*4]*24)['accuracy'],.25)
        rows[0]['split']='test'
        with self.assertRaises(ValueError):
            build(rows,encode)

    def test_compare(self):
        from .sql_compare import compare
        tasks = [dict(id=i,gold=i,db_sha256=str(i//2),token_sha256=str(i),prompt_sha256=str(i)) for i in range(4)]
        teacher = summarize(tasks,torch.eye(4).tolist())
        model = summarize(tasks,[[0]*4]*4)
        out = compare(dict(tasks=tasks),teacher,model)
        self.assertEqual((out['dbs'],out['delta_pp'],out['flips']),(2,-75,3))
        model['rows'][0]['token_sha256']='wrong'
        with self.assertRaises(ValueError):
            compare(dict(tasks=tasks),teacher,model)

    def test_exact(self):
        from .sql_exact import interval
        tasks = [dict(id=i,gold=i,db_sha256=str(i//2),token_sha256=str(i),prompt_sha256=str(i)) for i in range(4)]
        teacher = summarize(tasks,torch.eye(4).tolist())
        model = summarize(tasks,[[0]*4]*4)
        self.assertEqual(interval(dict(tasks=tasks),teacher,model),[-100.,-50.])
