"""CPU checks only. No checkpoints or Transformers dependency required."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np
from torch import nn
from torch.nn import functional as F

from . import calibrate, inventory, prune
from .compact import Ridge, allocate, sensitivity
from .artifact import recipe, load_compact
from .distill import capture_targets, fit_bias
from .contexts import augment, RU, EN
from .quant import QuantLinear, activation, pack, quantize, unpack


class Tiny(nn.Module):
    def __init__(self, h=16):
        super().__init__()
        self.embeddings = nn.Identity()
        self.encoder = nn.Module()
        layer = nn.Module()
        self.encoder.layer = nn.ModuleList([layer])
        layer.intermediate, layer.output = nn.Module(), nn.Module()
        layer.intermediate.dense = nn.Linear(h, 2*h)
        layer.output.dense = nn.Linear(2*h, h)

    def forward(self, input_ids, attention_mask):
        layer = self.encoder.layer[0]
        x = layer.output.dense(F.gelu(layer.intermediate.dense(self.embeddings(input_ids))))
        return SimpleNamespace(last_hidden_state=x)


class TestInference(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.batch = dict(input_ids=torch.randn(4, 8, 16),
                          attention_mask=torch.randint(0, 2, (4, 8)))

    def test_mean_and_shapes(self):
        for mode in ("function", "magnitude", "random", "variance"):
            model = Tiny()
            count = inventory(model)
            mask = self.batch["attention_mask"].bool()
            y = model(**self.batch).last_hidden_state[mask]
            stats = calibrate(model, [self.batch], width=4)
            layer = model.encoder.layer[0]
            if mode == "function":
                a = F.gelu(layer.intermediate.dense(self.batch["input_ids"]))[mask]
                w = layer.output.dense.weight
                scores = torch.stack([(a[:, i:i+4] @ w[:, i:i+4].T).var(0, correction=0).sum()
                                      for i in range(0, 32, 4)])
                smallest = int(scores.argmin()) * 4
            log = prune(model, stats, drop=.125, mode=mode, width=4)
            if mode == "function":
                self.assertEqual(log["layers"][0]["removed"], list(range(smallest, smallest+4)))
            self.assertEqual(tuple(layer.intermediate.dense.weight.shape), (28, 16))
            self.assertEqual(count["state_bytes"] - inventory(model)["state_bytes"], 4*33*4)
            z = model(**self.batch).last_hidden_state[mask]
            torch.testing.assert_close(y.mean(0), z.mean(0))

    def test_roundtrip(self):
        w = torch.randn(128, 256)
        w[0].zero_()
        for bits in (4, 8):
            code, aux = pack(w, bits)
            self.assertEqual(code.nbytes, w.numel()*bits//8)
            w2 = unpack(code, aux, bits, w.dtype)
            self.assertLess((w2-w).norm()/w.norm(), .12 if bits == 4 else .01)
            self.assertTrue(torch.allclose(w2[0], w[0]))
            model = Tiny(h=128)
            size = inventory(model)
            info = quantize(model, bits, native=False)
            self.assertLess(info["packed_weight_and_aux_bytes"], info["source_weight_bytes"])
            self.assertEqual(inventory(model), size)

    def test_sensitivity(self):
        model = Tiny()
        stats = calibrate(model, [self.batch], 4)
        with torch.no_grad():
            sensitivity(model, [self.batch], stats, 4)
        self.assertTrue(all(p.requires_grad and p.grad is None for p in model.parameters()))
        self.assertTrue((stats[0]["project"] <= stats[0]["channel"] + 1e-8).all())
        self.assertTrue(stats[0]["center"].isfinite().all())
        for key, n in [("block", 8), ("channel", 32)]:
            scores = stats[0][key]
            self.assertEqual(len(scores), n)
            self.assertGreater(scores.sum(), 0.)
            budgets = allocate(stats, [0], .5, unit=8, kind=key)
            self.assertEqual(budgets, {0: 16})

    def test_int8(self):
        if not hasattr(torch, "_int_mm"):
            self.skipTest("No int8 CPU kernel")
        w, x, b = torch.randn(128, 256), torch.randn(1, 7, 256), torch.randn(128)
        code, aux = pack(w, 8)
        m = QuantLinear(code, aux, b, 8)
        q, sx = activation(x)
        ref = F.linear(q.float()*sx, unpack(code, aux, 8, w.dtype), b)
        torch.testing.assert_close(m(x), ref, atol=1e-4, rtol=1e-4)
        other = QuantLinear.from_state(m.state_dict(), "", 8, 128)
        torch.testing.assert_close(other(x), m(x), atol=0, rtol=0)

    def test_recipe(self):
        model, copy = Tiny(), Tiny()
        copy.load_state_dict(model.state_dict())
        stats = calibrate(model, [self.batch], width=4)
        manifest = prune(model, stats, drop=.25, width=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"mask.pt"
            recipe(model, manifest, path)
            adapter = Path(tmp)/"example.pt"
            torch.save({"layers": [0]}, adapter)
            with self.assertRaises(ValueError):
                load_compact(copy, path, adapter)
            other = Tiny()
            other.load_state_dict(copy.state_dict())
            old = [other.encoder.layer[0].output.dense.bias.detach().clone()]
            with torch.no_grad():
                other.encoder.layer[0].output.dense.bias.add_(.1)
            load_compact(other, path, adapter, old)
            torch.testing.assert_close(other.encoder.layer[0].output.dense.bias,
                                       model.encoder.layer[0].output.dense.bias+.1)
            load_compact(copy, path)
        for k, a in model.state_dict().items():
            torch.testing.assert_close(a, copy.state_dict()[k], atol=0, rtol=0)

    def test_distillation(self):
        model = Tiny()
        targets = capture_targets(model, [self.batch])
        stats = calibrate(model, [self.batch], width=4)
        manifest = prune(model, stats, drop=.25, width=4)
        before = {k: p.detach().clone() for k, p in model.named_parameters()}
        with torch.no_grad():
            info = fit_bias(model, [self.batch], targets, manifest, steps=8)
        self.assertEqual(info["trainable"], 16)
        self.assertLess(info["trace"][-1][-1], info["trace"][0][-1])
        for k, p in model.named_parameters():
            self.assertEqual(torch.equal(before[k], p), not k.endswith("output.dense.bias"))

    def test_rank_gain_recipe(self):
        model, copy = Tiny(), Tiny()
        copy.load_state_dict(model.state_dict())
        targets = capture_targets(model, [self.batch])
        stats = calibrate(model, [self.batch], width=4)
        manifest = prune(model, stats, drop=.25, width=4)
        gains = {}
        docs = F.normalize(torch.randn(9, 16), dim=1)
        info = fit_bias(model, [self.batch], targets, manifest, steps=8, gains=gains, docs=docs)
        self.assertEqual(info["trainable"], 16+24)
        self.assertFalse(torch.all(gains[0] == 1))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"gain.pt"
            recipe(model, manifest, path, gains=gains)
            load_compact(copy, path)
        for k, a in model.state_dict().items():
            torch.testing.assert_close(a, copy.state_dict()[k], atol=0, rtol=0)

    def test_ridge(self):
        rng = np.random.default_rng(98)
        a, b, c = [rng.normal(size=s).astype(np.float16) for s in [(16, 2), (2, 16), (16,)]]
        y = rng.normal(size=(4, 16)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"head.npz"
            np.savez(path, left=a, right=b, bias=c)
            head = Ridge(path)
        ref = y+(y@a.astype(np.float32))@b.astype(np.float32)+c
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        np.testing.assert_allclose(head(torch.from_numpy(y)).numpy(), ref, atol=1e-6)

    def test_factors(self):
        model, copy = Tiny(), Tiny()
        copy.load_state_dict(model.state_dict())
        targets = capture_targets(model, [self.batch])
        stats = calibrate(model, [self.batch], width=4)
        manifest = prune(model, stats, drop=.25, width=4)
        factors = {}
        info = fit_bias(model, [self.batch], targets, manifest, steps=8, factors=factors, rank=2)
        self.assertEqual(info["trainable"], 16+(16+24)*2)
        self.assertTrue(torch.any(factors[0][1] != 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"rank.pt"
            recipe(model, manifest, path, factors=factors)
            load_compact(copy, path)
        for k, a in model.state_dict().items():
            torch.testing.assert_close(a, copy.state_dict()[k], atol=0, rtol=0)

    def test_length_shift(self):
        data = ["unchanged"]*6+["Как?", "How?"]
        self.assertEqual(augment(data), data[:6]+[RU+"Как?", EN+"How?"])


if __name__ == "__main__":
    unittest.main()
