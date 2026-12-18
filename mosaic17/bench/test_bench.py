import unittest
from copy import deepcopy

import torch
from train import build_model

from .metrics import check, summarize
from .paths import install


class TestBench(unittest.TestCase):
    def test_paths(self):
        torch.set_num_threads(1)
        initial = build_model("bank:matrix_gate", 170704, d=32, heads=4,
                              layers=6, hidden=96, context=8)
        data = torch.randint(4096, (2, 8))

        def snapshot(path, amp):
            m = deepcopy(initial)
            install(m.ffn, path)
            opt = torch.optim.AdamW(m.parameters(), lr=.00075, betas=(.9, .95),
                                    weight_decay=.1)
            with torch.no_grad(), torch.autocast("cpu", enabled=amp):
                _, past = m(data[:, :-1], use_cache=True)
                tail = m(data[:, -1:], past=past)
            with torch.autocast("cpu", enabled=amp):
                out = m(data)
                loss = torch.nn.functional.cross_entropy(out.flatten(0, 1), data.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
            return dict(logits=[out.detach(), tail], grad=[p.grad for p in m.parameters()],
                        delta=[p.detach()-q.detach() for p, q in zip(m.parameters(), initial.parameters())])

        for amp in (False, True):
            ref = snapshot("stock", amp)
            for path in ("views", "pack", "fusion"):
                with self.subTest(path=path, amp=amp):
                    res = check(ref, snapshot(path, amp), "bf16" if amp else "fp32")
                    self.assertTrue(res["passed"], res)

    def test_stats(self):
        rows = [[dict(side=s, tok_s=n) for s, n in zip("ABBA", [1, 3, 5, 3])]]
        self.assertEqual(summarize(rows)["ratio"], [2., 2., 2.])


if __name__ == "__main__":
    unittest.main()
