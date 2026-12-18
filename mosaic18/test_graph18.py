"""CPU controls for the equivalence harness. GPU replay is tested by bench18."""
import unittest
import torch
from .accelerate18 import backward
from .check_graph18 import validate


class Eager:
    def __init__(self, model, x, y, amp, keep_logits):
        self.model, self.amp, self.prepare_s = model, amp, 0.

    def __call__(self, x, y):
        loss, self.logits = backward(self.model, x, y, self.amp)
        return loss


class BadGrad(Eager):
    def __call__(self, x, y):
        loss = super().__call__(x,y)
        next(self.model.parameters()).grad.neg_()
        return loss


class Stale(Eager):
    def __call__(self, x, y):
        if not hasattr(self, "first"):
            self.first = x, y
        return super().__call__(*self.first)


class TestGraph(unittest.TestCase):
    def test_controls(self):
        torch.manual_seed(101)
        batches = [(torch.randint(0, 16, (2,8)), torch.randint(0,16,(2,8))) for _ in range(4)]
        for amp in (False,True):
            for cls in (Eager,BadGrad,Stale):
                result = validate(lambda: torch.nn.Embedding(16,16), batches, amp,
                                  lambda m: torch.optim.AdamW(m.parameters()), cls)
                self.assertEqual(result['passed'], cls is Eager, result)
