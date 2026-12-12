"""Check the optional training prototype against the original shared-8."""

import os
import unittest
from contextlib import nullcontext

import torch

from experiments.hoisted_shared8 import HoistedShared8
from lm_models import build_model


class HoistedShared8Tests(unittest.TestCase):
    def test_logits_and_gradients(self):
        device = torch.device(os.environ.get("REMOTIF_EQ_DEVICE", "cpu"))
        for autocast in (False, True):
            with self.subTest(device=device, autocast=autocast):
                torch.manual_seed(42)
                dtype = torch.float32 if autocast else torch.float64
                shared = build_model("motif_small", 256, 256).to(device=device, dtype=dtype)
                hoisted = HoistedShared8(256, 256).to(device=device, dtype=dtype)
                hoisted.load_state_dict(shared.state_dict(), strict=True)
                tokens = torch.randint(256, (2, 17), device=device)
                precision = torch.autocast(device.type, dtype=torch.bfloat16) if autocast else nullcontext()
                with precision:
                    expected = shared(tokens)
                    actual = hoisted(tokens)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

                grad = torch.randn_like(expected)
                expected.backward(grad)
                actual.backward(grad)
                hoisted_params = dict(hoisted.named_parameters())
                for name, p in shared.named_parameters():
                    compare = hoisted_params[name].grad
                    # Only the shared-bank reduction groups multiple uses differently.
                    if name.startswith("basis."):
                        atol = 1e-6 if autocast else 1e-11
                        rtol = 2e-5 if autocast else 1e-11
                    else:
                        atol = rtol = 0
                    torch.testing.assert_close(compare, p.grad, atol=atol, rtol=rtol,
                                               msg=lambda detail: f"{name}: {detail}")
