import json
import math
import tempfile
import unittest
from pathlib import Path

from lr_check import DATA_SHA, GRID, select


class SelectionTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)

    def write(self,lr,nll,seed=197,**overrides):
        path=self.root/f"model_{seed}_{lr}"
        path.mkdir(exist_ok=True)
        cfg=dict(seed=seed,lr=lr,steps=4096,batch=32,model={},**overrides)
        docs=[dict(id=i,n_tokens=n,nll_sum=n*nll) for i,n in enumerate([5000]*59+[26863])]
        endpoint=dict(step=4096,tokens=4096*8192,train_s=50)
        rows=[dict(event="start",config=cfg,data_sha256=DATA_SHA),
              dict(event="dev",step=512,ppl=1),
              dict(event="dev",docs=docs,n_tokens=321863,nll_sum=nll*321863,
                   ppl=math.exp(nll),**endpoint),dict(event="end",**endpoint)]
        (path/"metrics.jsonl").write_text("\n".join(map(json.dumps,rows)))

    def test_selection(self):
        low,high=GRID
        self.write(low,4)
        with self.assertRaises(FileNotFoundError):
            select(self.root,"model")
        self.write(high,4)
        self.assertEqual(select(self.root,"model")["lr"],low)
        self.write(high,3)
        self.assertEqual(select(self.root,"model")["lr"],high)
        self.write(high,6,211)
        self.write(low,4,211)
        self.assertEqual(select(self.root,"model",(197,211))["lr"],low)
        self.write(high,3,clip=0.1)
        with self.assertRaisesRegex(ValueError,"different settings"):
            select(self.root,"model")
