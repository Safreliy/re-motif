import unittest

import torch

if __package__:
    from .probe_hierarchy import probe
    from .model import Model, Config
else:
    from probe_hierarchy import probe
    from model import Model, Config


class Interventions(unittest.TestCase):
    def test_restore(self):
        for kind in ("hier", "flat"):
            torch.manual_seed(7)
            m = Model(Config(vocab=64, d=16, heads=2, seq=8, layers=6,
                             hidden=32, blocks=8, ports=4, kind=kind))
            x = torch.randint(64, (2, 8))
            baseline = m(x)
            graph = m.graph()

            def evaluate(net):
                return dict(nll_sum=float((net(x)-baseline).square().mean()), n_tokens=16)

            rows = probe(m, evaluate)
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(r["delta_nats"] > 0 for r in rows[1:]))
            self.assertEqual(rows[7]["layers"], [0, 2])
            self.assertEqual(rows[8]["layers"], [1, 3])
            self.assertEqual(sum(a != b for a, b in zip(rows[0]["routes"], rows[-1]["routes"])), 4)
            self.assertEqual(m.graph(), graph)
            torch.testing.assert_close(m(x), baseline)
            self.assertTrue(m.training)

            def fail(net):
                if net.graph() != graph:
                    raise RuntimeError("swap interrupted")
                return evaluate(net)

            with self.assertRaisesRegex(RuntimeError, "swap interrupted"):
                probe(m, fail)
            self.assertEqual(m.graph(), graph)
            self.assertTrue(m.training)


if __name__ == "__main__":
    unittest.main()
