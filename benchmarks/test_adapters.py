"""External data, placement, and control invariants."""

from collections import Counter
from types import SimpleNamespace
import unittest

import torch

from .clrs import NodeProcessor, accuracy, adapt_batch, meta_episode
from .models import accounting, make_model, placement
from .vision import load_omniglot, make_episode


class BenchmarkTests(unittest.TestCase):
    def test_episodes_are_paired_and_disjoint(self):
        groups = {"alphabet": {str(i): torch.arange(20).view(-1, 1) + 100 * i for i in range(6)}}
        support, ys, query, yq, metadata = make_episode(groups, 320, 5)
        self.assertEqual(metadata, make_episode(groups, 320, 5)[-1])
        self.assertFalse(set(support.flatten().tolist()) & set(query.flatten().tolist()))
        self.assertEqual(ys.sum(0).tolist(), [5] * 5)
        self.assertEqual(yq.sum(0).tolist(), [15] * 5)
        with self.assertRaises(PermissionError):
            load_omniglot("missing", "test")

    def test_active_budgets_match(self):
        variants = ("coherent", "independent", "closed", "untied", "compact")
        for graph in (11, 12, 13, 14, 21, 22, 31, 32):
            counts = {variant: accounting(make_model(variant, 196, 5),
                                          placement(graph, closed=variant == "closed"))
                      for variant in variants}
            self.assertEqual({count["adaptation"] for count in counts.values()}, {2560})
            core_total = counts["coherent"]["prior_total"]
            for variant in ("independent", "closed"):
                self.assertEqual(core_total, counts[variant]["prior_total"])
            self.assertLess(abs(counts["compact"]["prior_total"] / core_total - 1), 0.01)

    def test_stage_banks_and_placement_split(self):
        graphs = [placement(graph) for graph in (11, 12, 13, 14, 21, 22, 31, 32)]
        for graph in graphs:
            base = Counter(o.type_id for o in graph.occurrences)
            for phase in range(3):
                self.assertEqual(base, Counter(o.phase_types[phase] for o in graph.occurrences))
            self.assertTrue(any(len(set(o.phase_types)) > 1 for o in graph.occurrences))
        self.assertFalse(any(train == valid for train in graphs[:4] for valid in graphs[4:]))

    def test_clrs_input_and_mask_one(self):
        keys = torch.tensor([[0.1, 0.9, 0.3], [0.2, 0.5, 0.8]])
        positions = torch.arange(3).expand_as(keys)
        target = torch.tensor([0.7, 0.3])
        points = [SimpleNamespace(name=n, data=x) for n, x in
                  (("key", keys), ("pos", positions), ("target", target))]
        features = SimpleNamespace(inputs=points, hints=("unused",))
        output = SimpleNamespace(name="return", data=[[0, 1, 0], [0, 1, 0]])
        batch, labels = adapt_batch("binary_search", features, (output,))
        self.assertEqual(batch.shape, (2, 3, 4))
        torch.testing.assert_close(batch[:, :, 2], target[:, None].expand_as(keys))
        self.assertEqual(accuracy(labels, labels), 1.0)
        output.data = [[1, 1, 0], [0, 1, 0]]
        with self.assertRaises(ValueError):
            adapt_batch("binary_search", features, (output,))


    def test_clrs_processor_can_adapt_at_both_lengths(self):
        from nsgraph.training import train_step

        graph = placement(31)
        model = NodeProcessor("coherent")
        optimizer = torch.optim.AdamW(model.parameters())
        for length in (16, 64):
            inputs = torch.randn(6, length, 4)
            target = torch.eye(length)[:6]
            episode, ids = meta_episode([(inputs, target)], graph, episode_id=1,
                                        seed=10, support=2, query=3)
            self.assertFalse(set(ids["support_ids"]) & set(ids["query_ids"]))
            train_step(model, optimizer, [episode], steps=1, lr=0.1)
            self.assertEqual(model.accounting(graph, length)["adaptation"], 2560)


if __name__ == "__main__":
    unittest.main()
