"""Run with python -m unittest discover -s tests -p test_lm_models.py."""
import unittest

import torch
from torch.nn import functional as F

from lm_models import Basis, build_model


class LanguageModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)

    def test_size_and_layout(self):
        for variant, count, types in (
            ("dense", 6693376, 0), ("motif", 6699520, 32), ("motif_small", 6498304, 8)
        ):
            model = build_model(variant, 256, 256)
            stats = model.stats()
            self.assertEqual(stats["parameters"], count)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)
            self.assertEqual(stats["basis_parameters"], types * (2 * 64**2 + 3 * 64))
            if types:
                self.assertEqual(stats["uses_per_type"], [128 // types] * types)
                for i in range(types):
                    layers = sum(i in row for row in stats["layout"])
                    self.assertGreaterEqual(layers, 4)
            else:
                self.assertEqual(stats["occurrences"], 0)

    def test_causality_and_training(self):
        x = torch.randint(256, (2, 17))
        changed = x[:, :-1].clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % 256
        for variant in ("dense", "motif", "motif_small"):
            model = build_model(variant, 256, 16)
            with self.assertRaises(ValueError):
                model(x)
            logits = model(x[:, :-1])
            self.assertEqual(logits.shape, (2, 16, 256))
            with torch.no_grad():
                torch.testing.assert_close(logits[:, :8], model(changed)[:, :8])
                torch.testing.assert_close(logits[:, :8], model(x[:, :8]))
            F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()).backward()
            for name, p in model.named_parameters():
                self.assertIsNotNone(p.grad, name)
                self.assertTrue(torch.isfinite(p.grad).all(), name)
                self.assertGreater(p.grad.abs().sum().item(), 0, name)
            if model.basis is not None:
                for p in model.basis.parameters():
                    self.assertTrue((p.grad.flatten(2).abs().sum(-1) > 0).all())

    def test_reuse_against_independent_occurrences(self):
        # Each independent slot starts as a copy. The shared gradients must
        # equal sums across copies, including repeated IDs within a layer.
        for size in (8, 32):
            bank = Basis(size).double()
            x = torch.randn(8, 2, 3, 1024, dtype=torch.double)
            ids = bank.layout.flatten()
            w = bank.weight.detach()[ids].requires_grad_()
            b = bank.bias.detach()[ids].requires_grad_()
            outputs = []
            for i, slot in enumerate(x.view(8, 2, 3, 16, 64).permute(
                    0, 3, 1, 2, 4).reshape(128, 6, 64)):
                h = F.silu(slot + b[i, 0])
                h = h + F.silu(h @ w[i, 0] + b[i, 1])
                outputs.append(h + F.silu(h @ w[i, 1] + b[i, 2]))
            reference = torch.stack(outputs).view(8, 16, 6, 64).transpose(1, 2).reshape_as(x)
            actual = torch.stack([bank(row, layer) for layer, row in enumerate(x)])
            torch.testing.assert_close(actual, reference)
            grad = torch.randn_like(reference)
            actual.backward(grad)
            reference.backward(grad)
            for shared, copies in ((bank.weight, w), (bank.bias, b)):
                expected = torch.zeros_like(shared).index_add_(0, ids, copies.grad)
                torch.testing.assert_close(shared.grad, expected)
