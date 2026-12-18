"""Synthetic dev only. Exercise the same teacher, bank, plan and SQL dispatch."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch
from . import frozen as f


class MockTeacher:
    config=NS(num_hidden_layers=40)
    device="cpu"

    def layer(self,i):
        return NS(mlp=NS(experts=None))

    def embed(self,ids):
        return torch.ones(1,ids.numel(),4)

    def step(self,layer,h,ids):
        return h

    def head(self):
        return torch.nn.Identity()

    def mixer(self):
        return torch.nn.Identity()


class Frozen(unittest.TestCase):
    def test_mock(self):
        with tempfile.TemporaryDirectory() as td:
            old = os.getcwd()
            try:
                os.chdir(td)
                self.run_mock()
            finally:
                os.chdir(old)

    def run_mock(self):
        for d in ("summaries","prose/summaries","model","data/spider","prose/data"):
            Path(d).mkdir(parents=True)
        Path("model/tokenizer.json").write_text("mock")
        Path("data/spider/dev.jsonl").write_text("mock")
        for j,(base,key) in enumerate((("./","pilot"),("prose/","prose"))):
            path = Path(base+"data/dev.jsonl")
            row = dict(id=j,domain="prose" if j else "python",split="dev",text=str(j),
                       sha256=hashlib.sha256(str(j).encode()).hexdigest())
            path.write_text(json.dumps(row))
            receipt = dict(files=dict(dev=dict(n=1,sha256=f.sha(path))),docs=[row])
            Path(base+f"summaries/{key}.json").write_text(json.dumps(receipt))
        tok = f.sha(Path("model/tokenizer.json"))
        q = dict(id=123,gold=0,choices=[0,1,2,3],db_sha256="x")
        record = dict(tokenizer=tok,source=f.sha(Path("data/spider/dev.jsonl")),tasks=[dict(length=2,**q)])
        Path("summaries/sql_dev.json").write_text(json.dumps(record))
        tokenizer = NS(no_padding=lambda:None,no_truncation=lambda:None,
                       encode=lambda x,**kw:NS(ids=[0,int(x),0]))
        from mosaic19.protocol import final_sql
        modules = {"tokenizers":NS(Tokenizer=NS(from_file=lambda f:tokenizer)),
                   "mosaic19.model19.teacher":NS(Teacher=MockTeacher),
                   "mosaic19.controls.packed":NS(load_dp=lambda *a,**kw:torch.nn.Identity()),
                   "mosaic19.bank":NS(Bank=lambda p:torch.nn.Identity()),
                   "mosaic19.protocol.final_sql":NS(evaluate=final_sql.evaluate,summarize=final_sql.summarize,prompts=lambda split:[dict(ids=[1,2],**q)])}
        man = dict(tokenizer=tok,variants=dict(bank40=dict(banks={}),b7=dict(banks={}),
                                               t4=dict(plan="t4"),m8=dict(plan="m8")))
        with patch.dict(sys.modules,modules),patch.object(f,"freeze",return_value=man),patch("builtins.print"):
            f.evaluate(man,"mock","dev")
            d=json.loads(Path("summaries/network_frozen_dev.json").read_bytes())
            self.assertEqual(set(d["sql"]),set(man["variants"])|{"teacher"})
            self.assertEqual(d["sql"]["teacher"],f.sql_score(f.sql_tasks("dev"),lambda *_:[1]*4))
            for g in (d,d["prose"]):
                for k in man["variants"]:
                    self.assertEqual(g["summary"]["teacher"],g["summary"][k])
            with self.assertRaises(FileExistsError):
                f.evaluate(man,"mock","dev")
