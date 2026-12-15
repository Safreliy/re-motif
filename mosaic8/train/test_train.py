"""Tiny random CPU model for algebra only. No retrieval evidence."""
import tempfile
import json
from types import SimpleNamespace
import unittest
import numpy as np
from pathlib import Path

import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from .adapter import Suffix, METHODS
from .maps import apply_map, restore_model, retained_bytes
from .pairs import schedule, objective, mine, english_targets
from .groups import label_units
from .plan import build
from .swap import inputs, sha
from .replay import digest
from .codec import encode_map,decode_map
from .bundle import GroupBank
from .audit_cycle import bootstrap
from .factorial import assemble
from .select_dev import choose
from .compose_ce import export


def tiny():
    torch.manual_seed(71)
    c = XLMRobertaConfig(vocab_size=64, hidden_size=16, intermediate_size=64,
                         num_attention_heads=4, num_hidden_layers=3)
    c._attn_implementation = "sdpa"
    return XLMRobertaModel(c).eval().requires_grad_(False)


class Algebra(unittest.TestCase):
    def test_all(self):
        torch.set_num_threads(1)
        model = tiny()
        ids = torch.tensor([[2, 3, 1, 1], [3, 4, 5, 6]])
        mask = (ids != 1).long()
        additive = (1. - mask.float()[:, None, None]) * torch.finfo(torch.float).min
        def encode():
            return torch.nn.functional.normalize(model(ids, mask).last_hidden_state[:, 0])
        raw = encode()
        x = model(ids, mask, output_hidden_states=True).hidden_states[1]
        for method in METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                suffix = Suffix(model, 2, method, width=8, changes=1, rank=2)
                if method not in ("random","cross_random"):
                    opt = torch.optim.Adam(suffix.mods.parameters(), lr=.01)
                    for _ in range(2):
                        opt.zero_grad()
                        suffix(x, additive)[:, 0].sum().backward()
                        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all()
                                            for v in suffix.mods.parameters() if v.requires_grad))
                        opt.step()
                trained = suffix(x, additive).detach()
                path = Path(tmp) / "map.pt"
                torch.save(suffix.export("pg", 71), path, _use_new_zipfile_serialization=False)
                apply_map(model, path)
                baked = encode()
                if method == "address":
                    self.assertEqual(retained_bytes(model),2 * 16*64*4)
                torch.testing.assert_close(baked, trained, atol=.0005, rtol=0)
                apply_map(model, path)
                self.assertTrue(torch.equal(encode(), baked))
                restore_model(model)
                self.assertEqual(retained_bytes(model),0)
                self.assertTrue(torch.equal(encode(), raw))

    def test_pages(self):
        docs = [{"id":str(i), "page":p} for i,p in enumerate(["a","a","b","c","d"])]
        index = torch.eye(5)
        teacher = torch.tensor([[.1,.2,.3,.4,.5]])
        with tempfile.TemporaryDirectory() as tmp:
            q = [{"id":"one", "pos":["a","b"], "neg":["b","c"]}]
            c, p = mine(q, docs, teacher, index, 4, Path(tmp)/"pairs.jsonl")
            self.assertEqual(c.tolist(), [[1,2,3,4]])
            self.assertEqual(p.tolist(), [[True,True,False,False]])
            self.assertTrue(torch.isfinite(objective(teacher,teacher,index,c,p)[0]))
            for mode in ("batch","hybrid","smooth"):
                q = teacher.clone().requires_grad_()
                value, _ = objective(q,teacher,index,c,p,mode=mode,
                                     pages=torch.tensor([0,0,1,2,3]))
                value.backward()
                self.assertTrue(torch.isfinite(q.grad).all())
        self.assertEqual(len(schedule([5,6,7],2,10,1)),10)

    def test_grouping(self):
        torch.set_num_threads(1)
        model = tiny()
        ids = torch.tensor([[2, 3, 4, 5]])
        x = model(ids, output_hidden_states=True).hidden_states[1]
        a, b = torch.randn(2,64), torch.randn(2,64)
        for method in ("random","angle","contrast"):
            labels = label_units(a,b,8,808,method)
            mod = Suffix(model,2,"both",8,1)
            mod.assign({1:labels[0],2:labels[1]})
            q = mod(x,None)
            q.sum().backward()
            self.assertIsNotNone(mod.mods[0].priority.grad)
            apply_map(model,mod.export("pg",1))
            r = torch.nn.functional.normalize(model(ids).last_hidden_state[:,0])
            torch.testing.assert_close(r,q)
            restore_model(model)

    def test_paired_control(self):
        model = tiny()
        for method in ("independent","paired","paired_random","paired_gain"):
            torch.manual_seed(81)
            mod = Suffix(model,2,method,8,1)
            w = torch.stack([m.u.detach().cpu() for m in mod.mods])
            if method == "independent":
                ref = w
            self.assertTrue(torch.equal(w,ref))

    def test_translation_targets(self):
        qs = [dict(id="x-"+k,lang=k,pos=["p"]) for k in ("ru","en")]
        self.assertEqual(english_targets(qs,torch.arange(2)).tolist(),[1,1])
        qs[1]["pos"] = ["q"]
        with self.assertRaises(ValueError):
            english_targets(qs,torch.arange(2))

    def test_plan(self):
        model = tiny()
        with tempfile.TemporaryDirectory() as tmp:
            selection = {}
            for domain in ("pg","fiqa"):
                path = Path(tmp)/(domain+".81.pt")
                torch.save(Suffix(model,2,"address",8,1).export(domain,81),path)
                variant = dict(domain=domain,method="address",group="contiguous",
                               base="BGE",summary_sha256="summary",eval_sha256=["d","q","i"],
                               maps=[dict(path=path.as_posix(),seed=81,sha256=sha(path),
                                          bytes=path.stat().st_size)])
                selection[domain] = {"address":variant}
            plan = build(dict(dev=[],seeds=[81],selection=selection),primary_only=True)
            args = SimpleNamespace(plan=Path(tmp)/"plan.json")
            args.plan.write_text(json.dumps(plan),encoding="utf-8")
            _,paths = inputs(args)
            self.assertEqual([p.stem for p in paths],["pg.81","fiqa.81","pg.81"])
            paths[1].write_bytes(b"bad")
            with self.assertRaises(ValueError):
                inputs(args)

    def test_map_fingerprint(self):
        a = dict(layers={4:dict(route=torch.tensor([1,2],dtype=torch.int16))},seed=1)
        b = dict(seed=1,layers={4:dict(route=a["layers"][4]["route"].clone())})
        self.assertEqual(digest(a),digest(b))
        b["layers"][4]["route"][0] = 2
        self.assertNotEqual(digest(a),digest(b))

    def test_exact_shared_bank(self):
        root = Path(__file__).parent/"results"/"ce5r_bundle"
        bank = GroupBank(root/"membership.pt")
        info = json.loads((root/"bundle.json").read_text("utf-8"))
        self.assertEqual(info["group_sha256"],bank.sha256)
        for filename,row in info["files"].items():
            path = root/filename
            self.assertEqual(sha(path),row["sha256"])
            spec = bank.load(path)
            self.assertEqual(spec["domain"],row["domain"])
            for i,values in spec["layers"].items():
                self.assertEqual(values["group"].data_ptr(),bank.groups[i].data_ptr())
                calls = values["route"].long()
                self.assertEqual(int((calls!=i*128+torch.arange(128)).sum()),1)
                self.assertTrue(torch.all(calls//128==i))

    def test_cluster_bootstrap(self):
        # Two identical-sized and mixed-size draws can only yield 0, 1/3, 1.
        x = np.array([[0.],[0.],[1.]])
        y = bootstrap(x,["a","a","b"],np.random.default_rng(808),100)
        self.assertEqual(set(y[:,0]),{0.,1/3,1.})

    def test_finalists_and_reproducible_sequence(self):
        root = Path(__file__).parent
        plans = root/"plans"
        dev = json.loads((plans/"devall.json").read_text("utf8"))
        self.assertEqual(choose(dev["dev"]),dev["selection"])
        for row in dev["dev"]:
            self.assertEqual([m["seed"] for m in row["maps"]],[81,82,83])
            for name in ("ndcg10","recall50","bytes"):
                self.assertAlmostEqual(float(np.mean([m[name] for m in row["maps"]])),row[name])
        inv = json.loads((root/"results/q2_inventory.json").read_text("utf8"))
        runs = {}
        for path,i in inv["files"].items():
            source = f'ce/fiqa6r/{i["method"]}.{i["seed"]}.pt'
            runs.setdefault(source,[]).append(dict(path=path,bytes=i["file_bytes"],
                bits=i["bits"],ranks_sha256=i["original_ranks_sha256"],sha256=i["sha256"]))
        manifest = json.loads((plans/"ce_selection.json").read_text("utf8"))
        with tempfile.TemporaryDirectory() as t:
            plan,fresh = export(dev,dict(runs=runs),inv["pack_sha256"],Path(t))
            self.assertEqual(sha(Path(t)/"ce_sequence.json"),manifest["sequence_sha256"])
            self.assertEqual(sha(plans/"ce_sequence.json"),manifest["sequence_sha256"])
            self.assertEqual(fresh["variants"][1:],manifest["variants"][1:])
            self.assertEqual(len(plan["paths"]),96)
            self.assertEqual(len(plan["sequence"]),108)
            self.assertEqual(fresh["primary"],manifest["primary"])

    def test_crossover(self):
        model = tiny()
        a = Suffix(model,2,"axes",8,1).export("fiqa",81)
        b = Suffix(model,2,"axes_random",8,1).export("fiqa",81)
        ids = torch.tensor([[2,3,4,5]])
        self.assertIsNone(assemble(None,None))
        self.assertTrue(torch.equal(apply_map(model,a)(ids)[0],
                                    apply_map(model,assemble(a,a))(ids)[0]))
        c = assemble(a,b)
        for i,values in c["layers"].items():
            self.assertIs(values["route"],b["layers"][i]["route"])
            self.assertIs(values["scale"],a["layers"][i]["scale"])
            self.assertNotIn("route",assemble(a,None)["layers"][i])
            self.assertEqual(set(assemble(None,b)["layers"][i]),{"route"})
        b["seed"] = 82
        with self.assertRaises(ValueError):
            assemble(a,b)
        # The two domains must share exactly the same group partition.
        root = Path(__file__).parent/"results"/"ce5r_bundle"
        bank = GroupBank(root/"membership.pt")
        pg = bank.load(root/"pg5r.both_contrast.81.delta.pt")
        fiqa = bank.load(root/"fiqa5r.both_contrast.81.delta.pt")
        self.assertEqual(set(assemble(pg,fiqa)["layers"]),set(pg["layers"]))
        i = min(fiqa["layers"])
        fiqa["layers"][i]["group"] = fiqa["layers"][i]["group"].roll(1)
        with self.assertRaises(ValueError):
            assemble(pg,fiqa)

    def test_codec(self):
        model = tiny()
        ids = torch.tensor([[2,3,4,5]])
        mod = Suffix(model,2,"axes",8,1)
        with torch.no_grad():
            for var in mod.mods.parameters():
                var.add_(.1*torch.randn_like(var))
        source = mod.export("fiqa",81)
        for bits in (2,4,8):
            packed = encode_map(source,bits)
            unpacked = decode_map(packed)
            for i,row in unpacked["layers"].items():
                for name,v in row.items():
                    base = source["layers"][i][name]
                    if name=="route":
                        self.assertTrue(torch.equal(v,base))
                    else:
                        diff = (base - int(name!="shift")).abs().max()
                        error = diff/(2*(2**(bits-1)-1)) + .002
                        self.assertLess(float((v-base).abs().max()),float(error))
            self.assertTrue(torch.equal(apply_map(model,packed)(ids)[0],
                                        apply_map(model,unpacked)(ids)[0]))
        restore_model(model)


if __name__ == "__main__":
    unittest.main()
