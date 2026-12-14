"""Synthetic checks for summary statistics. No test labels or archives needed."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
import numpy as np

from audit import manifest, ROOT
from stats import records, describe, summarize, weights, key, REPS


def record(arm, task, seed, support, correct):
    y = np.repeat(np.arange(5),100)
    y[correct:] = (y[correct:]+1)%5
    return dict(method=arm,task=task,k=100,seed=seed,support=support,
                split="test",pred=y.tolist(),correct=correct,n=len(y))


class CheckStats(unittest.TestCase):
    def setUp(self):
        self.plan = manifest(ROOT/"manifest.json")
        self.fake = {f"c{i}":np.arange((i-12)*500,(i-11)*500).reshape(5,100).tolist() for i in range(12,20)}

    def test_gpu_metadata(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path/"00000.json").write_text('{"k":20}')
            meta = path/"prefix.json"
            meta.write_text('{"count":1}')
            self.assertEqual(list(records([path])), [{"k":20}])
            self.assertEqual(list(records([meta])), [{"count":1}])

    def test_cartesian(self):
        # Explicit, independently indexed bootstrap on a small crossed design.
        rng = np.random.Generator(np.random.PCG64(4004))
        shape = (3,2,4)
        tasks,seeds,supports = [rng.integers(d,size=(REPS,d)) for d in shape]
        a = np.arange(24).reshape(shape)**2
        means = a[tasks[:,:,None,None],seeds[:,None,:,None],supports[:,None,None,:]].mean((1,2,3))
        np.testing.assert_allclose(means,weights(shape)@a.ravel()/24)
        result = describe(dict(zip(np.ndindex(shape),a.ravel())))
        self.assertEqual(result["lo_adj"], np.quantile(means,.0125))

    def test_primary(self):
        rows = [record(m,t,s,r,200+s+r+(10 if m=="free_grow" else 0))
                for m,t,s,r in product(["free_grow","free_static"],self.fake,range(5),range(3))]
        prices = {key(row):dict(shared_bytes=320,task_bytes=80,disagree=0) for row in rows}
        result = summarize(rows,self.plan,"test",self.fake,prices)
        pair = result["pairs"][0]
        self.assertEqual(result["methods"][0]["bits"]["n16"],800)
        self.assertTrue(pair["planned_grid"])
        self.assertTrue(pair["accuracy_threshold"])
        self.assertFalse(pair["cost_threshold"])
        self.assertTrue(pair["exact_replay"])
        self.assertAlmostEqual(pair["lo_adj"],2)
        partial = summarize(rows[:-1],self.plan,"test",self.fake,prices)["pairs"][0]
        self.assertFalse(partial["planned_grid"])
        self.assertIsNone(partial["lo"])
        self.assertEqual(partial["a_unmatched"],1)

    def test_seedless_control(self):
        baseline = record("head_only","c12",0,0,250)
        rows = [record("free_grow","c12",s,0,250+5*s) for s in range(5)]
        result = summarize(rows+[baseline],self.plan,"test",self.fake)
        self.assertEqual(result["records"],6)
        pair = result["pairs"][0]
        self.assertTrue(pair["deterministic_b"])
        self.assertEqual((pair["n"],pair["mean"]),(5,2))
        self.assertEqual(result["methods"][1]["n"],1)

    def test_factorial(self):
        names = ("free_grow","free_static","fixed_grow","fixed_static")
        rows = [record(m,"c12",0,0,n) for m,n in zip(names,(300,260,245,240))]
        summary = summarize(rows,self.plan,"test",self.fake)
        effects = summary["factorial"][0]
        self.assertEqual(effects["growth"]["mean"],4.5)
        self.assertEqual(effects["wiring"]["mean"],7.5)
        self.assertEqual(effects["interaction"]["mean"],7)

    def test_replay_counter(self):
        row = record("free_grow","c12",0,0,240)
        cost = dict(shared_bytes=500,task_bytes=400,reference_correct=240,
                    correct=239,n=500,disagree=1)
        s = summarize([row],self.plan,"test",self.fake,{key(row):cost})
        self.assertEqual(s["methods"][0]["bits"]["disagree"],1)
        self.assertEqual(s["methods"][0]["mean"],48)
        for change in (dict(reference_correct=241),dict(disagree=0),dict(n=499)):
            with self.assertRaises(ValueError):
                summarize([row],self.plan,"test",self.fake,{key(row):{**cost,**change}})

    def test_rejection(self):
        a = record("free_static","c12",0,0,240)
        for rows in [[a,a],[dict(a,correct=20)],[dict(a,n=10)],[dict(a,task="c11")],
                     [dict(a,pred=[5]*500)],[dict(a,k=0)]]:
            with self.assertRaises(ValueError):
                summarize(rows,self.plan,"test",self.fake)

    def test_domain(self):
        ids = np.arange(10000).reshape(10,1000).tolist()
        rows = [dict(method="cnn",k=0,seed=s,support=0,task="c10all",n=10000,
                     pred=[s]*10000,split="test",correct=1000) for s in range(3)]
        result = summarize(rows,self.plan,"test",{"c10all":ids})
        self.assertEqual(result["methods"][0]["hi"],10)
        self.assertEqual(result["predictions"],30000)
        self.assertEqual(result["methods"][0]["axes"][0],["c10all"])


if __name__=="__main__":
    unittest.main()
