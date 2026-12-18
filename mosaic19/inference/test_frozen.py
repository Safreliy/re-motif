import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from .frozen import evaluate, plan_file, arguments
from .packed import Packed


class FrozenTests(unittest.TestCase):
    def test_reject_plan(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'dp_plan_m8.json'
            path.write_bytes(b'{}')
            with self.assertRaises(ValueError):
                plan_file('m8', Path(root))

    def test_args(self):
        for variant in ['k176','m8','m12']:
            args = arguments(variant,True,'dev')
            self.assertIn('--hot',args)
            self.assertEqual('--dp-plan' in args,variant!='k176')
            self.assertIn('--ordered-bank',args)

    def test_dev(self):
        model = lambda input_ids,use_cache: SimpleNamespace(
            last_hidden_state=torch.ones(1,input_ids.size(1),128,dtype=torch.bfloat16))
        head = Packed(torch.zeros(8,128),4,device='cpu')
        rows = []
        for i,(corpus,n) in enumerate([('pilot',256),('prose',34)]):
            tokens = torch.arange(n,dtype=torch.int32)%8
            rows.append((corpus,i,tokens.tolist(),hashlib.sha256(tokens.numpy().tobytes()).hexdigest()))
        source = SimpleNamespace(documents=lambda split: iter(rows),sql_tasks=lambda split:[split],
            sql_score=lambda tasks,predict:dict(tasks=tasks,scores=predict([3,4],[1,2])))
        log = []
        emit = lambda event,**data: log.append((event,data))
        evaluate(model,head,emit,'dev',source,'cpu')
        self.assertEqual([e for e,_ in log],['dev','dev','total','total','sql'])
        self.assertEqual(log[-1][1],dict(tasks=['dev'],scores=[0.,0.]))
        for i,n in enumerate([255,33]):
            self.assertEqual(log[i][1]['targets'],n)
            self.assertAlmostEqual(log[i+2][1]['ppl'],8,places=4)
        rows[0] = (*rows[0][:3],'bad')
        with self.assertRaisesRegex(ValueError,'digest'):
            evaluate(model,head,emit,'dev',source,'cpu')
