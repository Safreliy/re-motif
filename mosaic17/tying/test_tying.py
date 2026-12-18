import contextlib
import io
import json
import unittest

import torch

from . import Bank, MASKS


class TestTying(unittest.TestCase):
    def test_masks(self):
        x = torch.randn(12,3,8)
        def run(mask):
            torch.manual_seed(173)
            model = Bank("c_"+mask,8,16)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                out = torch.stack([model(t,i) for i,t in enumerate(x)])
                out.square().sum().backward()
            data = json.loads(log.getvalue())
            self.assertEqual(len(data["values"]),12)
            self.assertFalse(model.pending)
            return model,out.detach(),data
        clone,ref,probe = run("clone")
        for mask in MASKS:
            model,out,data = run(mask)
            n = 36 if mask in ("clone","private") else 32
            self.assertEqual(model.stats()["unique"],n*8*16)
            self.assertEqual(sum(row[-1] for row in data["pairs"]),36-n)
            if mask != "private":
                torch.testing.assert_close(out,ref,rtol=0,atol=0)
                self.assertEqual(probe["values"],data["values"])
                for j in range(3):
                    for k in range(model.counts[j]):
                        uses = [i for i,row in enumerate(model.maps) if row[j]==k]
                        expected = sum(clone.matrix(i,j).grad for i in uses)
                        torch.testing.assert_close(model.matrix(uses[0],j).grad,expected)
            opt = torch.optim.AdamW(model.parameters())
            opt.step()
            self.assertEqual(len(opt.state),n)
