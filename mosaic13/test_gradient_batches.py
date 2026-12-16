"""Multi-batch probe against single-batch implementation and disjoint document checks."""
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

if __package__:
    from .gradient_batches import run, summarize
    from .model import Model, Config
    from .diagnose import diagnose, dev_batch
else:
    from gradient_batches import run, summarize
    from model import Model, Config
    from diagnose import diagnose, dev_batch


class BatchTest(unittest.TestCase):
    def test_recompute_and_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"data.json").write_bytes(b"{}")
            np.arange(0,61*6,6,dtype="<i8").tofile(root/"dev.idx")
            (np.arange(360,dtype="<u2")%32).tofile(root/"dev.bin")
            models = {}
            for kind in ("shared","nearby"):
                path = root/(kind+"_17")
                path.mkdir()
                torch.manual_seed(17)
                model = Model(Config(kind=kind,d=8,heads=2,vocab=32,hidden=8))
                models[kind] = model
                state = dict(config=dict(model=vars(model.cfg),seed=17),step=4096,
                             model=model.state_dict(),data_sha256=hashlib.sha256(b"{}").hexdigest())
                torch.save(state,path/"last.pt")
            report = run(root,root,"cpu")
            self.assertEqual(len(report["summary"]["batches"]),7)
            x,y,ids = dev_batch(root,8,256,"cpu")
            first = report["raw"]["batches"][0]
            self.assertEqual(first["tokens"],40)
            self.assertEqual(first["docs"],ids)
            for name,model in models.items():
                ref = diagnose(model,x,y)
                cos = [b["pair_cos"] for b in ref["conflict"]]
                torch.testing.assert_close(torch.tensor(first[name]["cos"]),torch.tensor(cos))
            for item in report["summary"]["batches"]:
                self.assertEqual(item["closer"]["n"],18)
                self.assertEqual(item["farther"]["n"],4)
                self.assertEqual(item["unchanged"]["n"],2)
            report["raw"]["batches"][2]["docs"][0]=0
            with self.assertRaisesRegex(ValueError,"dev IDs"):
                summarize(report["raw"])


if __name__=="__main__":
    unittest.main()
