import math
import unittest
import tempfile
import json
from pathlib import Path

if __package__:
    from .evaluate_motifs import evaluate, compare, PRIMARY, FULL, SEEDS
else:
    from evaluate_motifs import evaluate, compare, PRIMARY, FULL, SEEDS


class PairedSplitTest(unittest.TestCase):
    def test_complete_matrix(self):
        plan = dict(selection_ids=list(range(8)), evaluation_ids=PRIMARY,
                    flat_control=[[0,1,6,7]], model_patch=dict(motif_routes=[[4,5,2,3]]))
        selection = dict(proposal=plan, data_sha256="synthetic")
        with tempfile.TemporaryDirectory() as root:
            runs = []
            for k in ("hier","flat"):
                for seed in SEEDS:
                    model = dict(kind=k)
                    if k == "hier":
                        model.update(plan["model_patch"])
                    routes = model.get("motif_routes",plan["flat_control"])
                    cfg = dict(model=model, seed=seed, steps=4096, batch=32, lr=.003)
                    docs = [dict(id=i,n_tokens=10,nll_sum=30) for i in FULL]
                    rows = [dict(event="start",data_sha256="synthetic",budget={},config=cfg,
                                 routes=routes),
                            dict(event="dev",step=4096,docs=docs,n_tokens=600,nll_sum=1800),
                            dict(event="end",step=4096,tokens=4096*8192,train_s=1.,routes=routes)]
                    path = Path(root)/(k+str(seed))
                    path.mkdir()
                    log = path/"metrics.jsonl"
                    log.write_text("\n".join(map(json.dumps,rows)))
                    runs.append(path)
            self.assertEqual(evaluate(selection,runs)["primary"]["geometric_ratio"],1.)
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                evaluate(selection,runs+[runs[0]])
            rows[1]["docs"][0]["nll_sum"] = 0
            log.write_text("\n".join(map(json.dumps,rows)))
            with self.assertRaisesRegex(ValueError,"Corrupted"):
                evaluate(selection,runs)

    def test_document_weights_and_selection_exclusion(self):
        runs = {}
        for k in ("hier","flat"):
            for seed in SEEDS:
                docs = []
                for i in FULL:
                    n = i+1
                    delta = (-5 if i < 8 else .1) if k == "hier" else 0
                    docs.append(dict(id=i,n_tokens=n,nll_sum=6*n+delta))
                runs[seed,k] = dict(docs=docs,common={},budget={},train_s=1.)
        primary = compare(runs,PRIMARY)
        self.assertAlmostEqual(math.log(primary["geometric_ratio"]),5.2/sum(range(9,61)))
        self.assertLess(compare(runs,FULL)["geometric_ratio"],1.)
        runs[61,"hier"]["docs"][0]["n_tokens"] = 2
        with self.assertRaisesRegex(ValueError,"document"):
            compare(runs,PRIMARY)


if __name__ == "__main__":
    unittest.main()
