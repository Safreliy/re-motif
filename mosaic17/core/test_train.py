"""Run from mosaic17 with python -m unittest core.test_train."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from train import batch_at, build_model, evaluate, run


class TrainerTests(unittest.TestCase):
    def test_budget(self):
        with torch.device('meta'):
            model = build_model()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 73425920)
        self.assertEqual(sum(p.numel() for p in model.ffn.parameters()), 18874368)

    def test_packed_order(self):
        stream = torch.arange(13)
        for step in range(1, 6):
            x, y = batch_at(stream, step, 2, 4)
            self.assertEqual(x.flatten().tolist(), [i % 13 for i in range(8*(step-1), 8*step)])
            self.assertTrue(torch.equal((x+1)%13, y))

    def test_decode(self):
        model = build_model(d=32, heads=2, layers=2, hidden=96, context=8).eval()
        tokens = torch.arange(12).view(2, 6)
        with torch.no_grad():
            _, cache = model(tokens[:, :-1], use_cache=True)
            out = model(tokens[:, -1:], past=cache)
            torch.testing.assert_close(out, model(tokens)[:, -1:], atol=2e-6, rtol=1e-5)

    def test_reload_and_time(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ['train','dev']:
                np.arange(36, dtype='<u2').tofile(root/(split+'.bin'))
            np.array([0,13,36], dtype='<i8').tofile(root/'dev.idx')
            (root/'tokenizer.json').write_text('{}')
            cfg = dict(seed=170701, d=32, hidden=96, layers=2, heads=2,
                       context=8, variant='narrow')
            a = SimpleNamespace(**cfg, out=root/'run', device='cpu', data=root,
                                steps=3, stop_at=2, seconds=0, lr=.00075, batch=2,
                                eval_every=1, log_every=32, save=True, dev_docs=0, probe=False)
            run(a)
            result = json.loads((a.out/'result.json').read_text())
            self.assertEqual(result['tokens'], 32)
            model = build_model(**cfg)
            model.load_state_dict(torch.load(a.out/'weights.pt', weights_only=True))
            dev = evaluate(model, root, 'dev', 2, 8, 'cpu', False)
            self.assertEqual(dev, result['dev'])
            self.assertEqual([r['tokens'] for r in dev['docs']], [12,22])
            self.assertAlmostEqual(dev['ppl'], math.exp(dev['nll_sum']/34))
            with self.assertRaises(FileExistsError):
                run(a)
            a.out = root/'timed'
            a.seconds = 1e-9
            run(a)
            timed = json.loads((a.out/'result.json').read_text())
            self.assertTrue(timed['budget_met'])
            self.assertEqual(timed['step'], 1)
