"""CPU-only end-to-end checks on synthetic documents, never read study data."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import train


class Replay(unittest.TestCase):
    def model(self):
        return train.build_model('narrow', 170701, d=32, heads=4, layers=2, hidden=96, context=8)

    def test_order_and_update(self):
        stream = torch.arange(19, dtype=torch.int32)
        x, y = train.batch_at(stream, 2, 2, 8)
        self.assertEqual(x.flatten().tolist(), [i % 19 for i in range(16, 32)])
        self.assertEqual(y.flatten().tolist(), [i % 19 for i in range(17, 33)])
        first, second = self.model(), self.model()
        before = first.embed.weight.detach().clone()
        for model in (first, second):
            opt = torch.optim.AdamW(model.parameters(), lr=.00075, betas=(.9,.95), weight_decay=.1)
            train.loss(model, x, y.long(), False).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            self.assertEqual(len(opt.state), len(list(model.parameters())))
        self.assertFalse(torch.equal(first.embed.weight, before))
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.no_grad()
    def test_decode(self):
        model = self.model().eval()
        ids = torch.arange(16).reshape(2, 8)
        _, cache = model(ids[:, :5], use_cache=True)
        for i in range(5, 8):
            logits, cache = model(ids[:, i:i+1], use_cache=True, past=cache)
            torch.testing.assert_close(logits, model(ids[:, :i+1])[:, -1:], atol=1e-6, rtol=1e-5)

    @torch.no_grad()
    def test_document_boundaries(self):
        model = self.model()
        with tempfile.TemporaryDirectory(dir='.') as folder:
            root = Path(folder)
            np.arange(17, dtype='<u2').tofile(root/'dev.bin')
            np.array([0, 4, 17], dtype='<i8').tofile(root/'dev.idx')
            result = train.evaluate(model, root, 'dev', 2, 8, 'cpu', False)
        self.assertEqual([row['tokens'] for row in result['docs']], [3,12])
        total = 0.
        for start, length in [(0,3), (4,8), (12,4)]:
            x = torch.arange(start, start+length).unsqueeze(0)
            total -= model(x).log_softmax(-1).gather(-1, (x+1).unsqueeze(-1)).double().sum().item()
        self.assertTrue(math.isclose(result['ppl'], math.exp(total/15), rel_tol=1e-6))
