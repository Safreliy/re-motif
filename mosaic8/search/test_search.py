import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mosaic8.search.bm25 import BM25
from mosaic8.search.__main__ import PageIndex, profile_maps
from mosaic8.search.evaluate import evaluate, metrics, rank
from mosaic8.search.index import load_index, text_hash, sha, mapped_folder


class RetrievalTest(unittest.TestCase):
    docs = [dict(id="a0", page="A", text="A term"), dict(id="b0", page="B", text="b"),
            dict(id="a1", page="A", text="term"), dict(id="c0", page="C", text="z")]
    queries = [dict(id="1", pos=["A"], neg=["B"]), dict(id="2",pos=["B"],neg=["A"])]
    d = np.array([[-4.,0.],[0.,20.],[1.,0.],[1.,1.]],dtype=np.float32)
    q = np.eye(2)

    def test_rebuilt_root(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"map.pt"
            path.write_bytes(b"map")
            cache = Path(tmp)/"cache"
            new = Path(tmp)/"clean"
            relative = Path("fiqa")/sha(path)
            self.assertEqual(mapped_folder(cache, "fiqa", path), cache/"reindex"/relative)
            self.assertEqual(mapped_folder(cache, "fiqa", path, new), new/relative)
            self.assertFalse(cache.exists())
            self.assertFalse(new.exists())

    def test_cosine_page_max(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"out.jsonl"
            result = evaluate(self.docs,self.queries,self.d,self.q,out)
            self.assertEqual(result,dict(n=2,ndcg10=1.,recall50=1.,contrast=1.))
            r = list(map(json.loads,out.read_text().splitlines()))
            self.assertEqual(r[0]["ranked"], ["A","C","B"])
            self.assertEqual(r[1]["ranked"], ["B","C","A"])
            matches = list(PageIndex(self.docs,self.d).hits(self.q[0],2))
            self.assertEqual([m["id"] for m in matches],["a1","c0"])

    def test_ties_and_blind(self):
        docs = [dict(page=str(j)) for j in range(90)]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"r.jsonl"
            result = rank(docs,[dict(id="x")],[np.zeros(90)],out)
            self.assertEqual(result,dict(n=1))
            self.assertEqual(json.loads(out.read_text())["ranked"],list(map(str,range(50))))

    def test_multi_positive(self):
        value = metrics(list(range(60)), [1,10,49,50])
        self.assertAlmostEqual(value["recall50"],.75)
        self.assertAlmostEqual(value["ndcg10"],1/math.log2(3)/sum(1/math.log2(i) for i in range(2,6)))

    def test_validation(self):
        for bad in (self.d[:1], self.d*0, self.d+np.nan):
            with self.assertRaises(ValueError):
                evaluate(self.docs,self.queries,bad,self.q)
        with self.assertRaises(ValueError):
            evaluate(self.docs,[dict(id="x",pos=["missing"])],self.d,self.q[:1])

    def test_index(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"docs.npy"
            x = np.ones((4,1024),dtype=np.float32)/32
            np.save(path,x)
            info = dict(config=dict(count=4,limit=256,sha_text=text_hash(self.docs)),sha256=sha(path))
            (root/"docs.json").write_text(json.dumps(info))
            np.testing.assert_array_equal(load_index(root,self.docs)[0],x)
            with self.assertRaises(ValueError):
                load_index(root,self.docs[::-1])
            np.save(path,-x)
            with self.assertRaises(ValueError):
                load_index(root,self.docs)

    def test_bm25_tf_length_and_idf(self):
        scores = BM25(self.docs).score("Term!")
        self.assertLess(scores[0],scores[2])
        self.assertEqual(scores[1],0)
        self.assertAlmostEqual(scores[2],math.log(2)*2.2/(1+1.2*(.25+.75/1.25)))



class ExtrasTest(unittest.TestCase):
    def test_rrf(self):
        from mosaic8.search.hybrid import fuse
        d = dict(ranked=["a","b","c"])
        l = dict(ranked=["b","c","a"],scores=[4.,0.,0.])
        self.assertEqual(fuse(d,l,1.,5)["ranked"],["b","a","c"])
        self.assertEqual(fuse(d,l,0.,5)["ranked"],d["ranked"])

    def test_bias_only(self):
        from mosaic8.search.ridge import apply
        p = dict(left=np.empty((2,0)), right=np.empty((0,2)), bias=np.array([-1,1]))
        v = apply(np.array([[1.,0.]],dtype=np.float32),p)
        np.testing.assert_allclose(v,[[0,1]])

    def test_token_status(self):
        import io
        from contextlib import redirect_stderr
        from types import SimpleNamespace
        from mosaic8.search.__main__ import token_status
        stream = io.StringIO()
        def tokenizer(text,**kwargs):
            return SimpleNamespace(input_ids=[0]*120)
        with redirect_stderr(stream):
            self.assertTrue(token_status(tokenizer,"q",96)["truncated"])
            self.assertFalse(token_status(tokenizer,"q",120)["truncated"])
            self.assertFalse(token_status(tokenizer,"q",256)["truncated"])
        self.assertEqual(stream.getvalue().count("--query-limit"),1)

    def test_cluster_resampling(self):
        from mosaic8.search.compare import paired
        d = np.array([[.1,0],[.3,.2],[.2,.1]])
        np.testing.assert_allclose(paired(d,["a","a","b"],100),[[.2,.2],[.1,.1]])

    def test_profile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(format="ce.sequence.v1",seeds=[82,81],datasets={},paths={})
            for domain in ("pg","fiqa"):
                plan["datasets"][domain] = dict(docs="docs",index="index")
                for seed in plan["seeds"]:
                    p = root/f"{domain}.{seed}.pt"
                    p.write_bytes(p.name.encode())
                    plan["paths"][p.name] = dict(domain=domain,roles=["address"],seed=seed,sha256=sha(p))
            path = root/"plan.json"
            path.write_text(json.dumps(plan))
            maps,checks = profile_maps(path,root)
            self.assertEqual(maps["pg"].name,"pg.81.pt")
            self.assertEqual(checks["pg"],("docs","index"))
            self.assertEqual(profile_maps(path,root,82)[0]["fiqa"].name,"fiqa.82.pt")
            maps["pg"].write_bytes(b"changed")
            with self.assertRaises(ValueError):
                profile_maps(path,root)
            with self.assertRaises(ValueError):
                profile_maps(path,root,91)

    def test_page_ties(self):
        docs = [dict(id=str(j),text="text",page=p) for j,p in enumerate("ABAAC")]
        matrix = np.array([[0,1],[1,0],[1,0],[1,0],[1,0]],dtype=np.float32)
        index = PageIndex(docs,matrix)
        self.assertEqual([x["id"] for x in index.hits(np.array([1.,0.]),3)],["2","1","4"])
