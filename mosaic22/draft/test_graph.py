"""Small CPU regression for physical sharing and connector gradients."""
from collections import Counter
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from mosaic22.draft.graph import ComposedDraft
from mosaic22.draft.train import fit


class Head(nn.Embedding):
    def rows(self, idx):
        return self.weight[idx]


class Bank(nn.Module):
    def __init__(self):
        super().__init__()
        for role in ("gate", "up", "down"):
            setattr(self, role, nn.Parameter(torch.randn(30, 1, 16) * 0.015))
        self.requires_grad_(False)


class GraphTest(unittest.TestCase):
    def test_graph_storage_and_frozen_target(self):
        torch.manual_seed(2201)
        head = Head(64, 16).requires_grad_(False)
        banks = (Bank(), Bank())
        embed = nn.Embedding(64, 16).requires_grad_(False)
        model = SimpleNamespace(embed_tokens=embed, layers=[
            SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(bank=bank))) for bank in banks
        ])
        examples = [
            (torch.rand(8, 16), torch.randint(0, 64, (8,)), torch.rand(8, 16),
             torch.randint(0, 64, (8, 32)), torch.rand(8, 32))
            for _ in range(2)
        ]
        for mode in ("shared", "private_copy", "no_bank"):
            graph = ComposedDraft(model, head, controls=mode, layers=(0, 1), width=8)
            snapshot = graph.inventory()
            before = graph.merge.weight.detach().clone()
            outcome = fit(graph, examples, examples, Counter(range(11)), checks=(1, 2))
            self.assertIn(outcome["selected_step"], (1, 2))
            self.assertFalse(torch.equal(before, graph.merge.weight))
            self.assertTrue(all(x["same_storage"] == (mode == "shared") for x in snapshot["bank_links"]))
            self.assertEqual(len(snapshot["bank_links"]), 0 if mode == "no_bank" else 6)
        self.assertTrue(all(p.grad is None for group in (*banks, head, embed) for p in group.parameters()))


if __name__ == "__main__":
    unittest.main()
