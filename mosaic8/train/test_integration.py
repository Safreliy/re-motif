"""Offline software integration test. The tiny random model is not a benchmark."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast
from . import pack, swap
from .__main__ import main, parse, encode
from .plan import build
from .select_dev import choose, rows
from .replay import replay
from .test_train import tiny


def write_records(path,values):
    path.write_text("".join(json.dumps(v)+"\n" for v in values),encoding="utf-8")


def fixture(root):
    model = tiny()
    model.save_pretrained(root/"model")
    words = ["[UNK]","[PAD]","[CLS]","[SEP]","alpha","beta","gamma","delta","test"]
    vocab = {w:i for i,w in enumerate(words)}
    core = Tokenizer(models.WordLevel(vocab=vocab,unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    core.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",special_tokens=[("[CLS]",2),("[SEP]",3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=core,pad_token="[PAD]",unk_token="[UNK]",
                                  cls_token="[CLS]",sep_token="[SEP]",model_max_length=96)
    tok.save_pretrained(root/"model")
    docs = [dict(id=str(i),page=str(i),text=w+" test") for i,w in enumerate(words[4:8])]
    samples = [dict(id="q"+str(i),text=w,lang="en",pos=[str(i)],family=str(i),neg=[])
               for i,w in enumerate(words[4:8])]
    for domain in ("pg","fiqa"):
        cache = root/"cache"/domain
        data = root/"data"/domain
        for folder in (cache,data):
            folder.mkdir(parents=True)
        train,dev = samples[:2],samples[2:]
        write_records(data/"docs.jsonl",docs)
        write_records(data/"train.jsonl",train)
        write_records(data/"dev.jsonl",dev)
        np.save(cache/"docs.npy",encode(model,tok,docs))
        np.save(cache/"train.npy",encode(model,tok,train))
        tokens = tok([r["text"] for r in train],padding=True,return_tensors="pt")
        states = model(**tokens,output_hidden_states=True).hidden_states
        torch.save(dict(input_ids=tokens.input_ids,attention_mask=tokens.attention_mask,
                        hidden=states[2]),cache/"train.pt")


class Integration(unittest.TestCase):
    def test_run(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            fixture(root)
            common = dict(model=str(root/"model"),data=str(root/"data"),
                          cache=str(root/"cache"),device="cpu")
            cmd = [arg for k,v in common.items() for arg in ("--"+k,v)]
            for domain in ("pg","fiqa"):
                # First attempt reads cached tokens, second reads cached states.
                main(parse(cmd+["--domain",domain,"--out",str(root/"ce"/domain),
                                "--methods","both,cross,address,lora,random_gain" if domain=="pg" else "both,address,lora,random_gain",
                                "--prefix","2","--depth","2" if domain=="pg" else "1",
                                "--steps","2","--batch","2","--width","8",
                                "--changes","1","--seeds","81"]))
            candidates = list(rows([root/"ce"],[81]))
            report = dict(dev=candidates,seeds=[81],selection=choose(candidates))
            stems = [str((root/"ce"/d/"both").as_posix()) for d in ("pg","fiqa")]
            cycle = build(report,cycles=[stems])
            plan = root/"plan.json"
            plan.write_text(json.dumps(cycle),encoding="utf-8")
            swap.run(SimpleNamespace(**common,out=str(root/"swap"),maps=None,plan=str(plan),
                                     labeled=False,compact=None,batch=2,repeats=1,split="dev"))
            result = json.loads((root/"swap"/"swap.json").read_text())
            returned = [r for r in result["runs"].values() if r["return_step"]]
            self.assertGreaterEqual(len(returned),3)
            for item in returned:
                for r in item["results"].values():
                    self.assertTrue(r["return_equal"] and r["return_ranks_equal"])
            pack.main(SimpleNamespace(**common,out=str(root/"packed"),variants=stems,
                                      evaluate=True,bits=[2,4,8],block=64,seeds=[81]))
            packed = json.loads((root/"packed"/"pack.json").read_text())
            self.assertEqual(len(packed["runs"]),2)
            replay(SimpleNamespace(**common,out=root/"replay",summary=root/"ce"/"pg"/"summary.json",
                                   methods="both",seeds="81"))
            out = json.loads((root/"replay"/"replay.json").read_text())
            self.assertTrue(out["checks"]["both.81"]["map_identical"])


if __name__=="__main__":
    unittest.main()
