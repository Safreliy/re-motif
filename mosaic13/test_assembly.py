import itertools
import unittest
import torch

if __package__:
    from .assembly import geometry, summarize, match_nearby
    from .diagnose import diagnose
    from .model import Config, Model
else:
    from assembly import geometry, summarize, match_nearby
    from diagnose import diagnose
    from model import Config, Model


class AssemblyTest(unittest.TestCase):
    def model(self,kind):
        torch.manual_seed(17)
        return Model(Config(kind=kind,seq=8,d=16,vocab=32,heads=2,hidden=24))

    def test_nearby(self):
        a = self.model("shared")
        b = self.model("nearby")
        rows = a.graph()["routes"]
        ordered = b.graph()["routes"]
        self.assertEqual(ordered,rows[::2]+rows[1::2])
        self.assertEqual(a.budget(),b.budget())
        for old,new in zip(a.parameters(),b.parameters()):
            torch.testing.assert_close(old,new,atol=0,rtol=0)
        scores = [geometry([rows[0],*p,rows[-1]])["distance"]
                  for p in itertools.permutations(rows[1:-1])]
        self.assertEqual(len(scores),24)
        self.assertEqual(geometry(rows)["distance"],max(scores))
        self.assertEqual(geometry(ordered)["distance"],min(scores))
        self.assertEqual(min(scores),44/24)
        self.assertEqual(max(scores),64/24)

    def test_pair_matching(self):
        x=torch.arange(8)[None]
        reports=[]
        for name in ("shared","nearby"):
            report=diagnose(self.model(name),x,2*x)
            report.update(config={"seed":17},step=10,data_sha256="abc",dev_docs=[0])
            reports.append(report)
        matched=match_nearby(*reports)
        self.assertEqual([matched[k]["n"] for k in ("closer","unchanged","farther")],[18,2,4])
        reports[1]["dev_docs"]=[1]
        with self.assertRaisesRegex(ValueError,"dev_docs"):
            match_nearby(*reports)

    def test_recompute(self):
        x=torch.arange(8)[None]
        for kind in ("shared","nearby","independent","random","learned"):
            report=diagnose(self.model(kind),x,2*x)
            report.update(config={"seed":17},step=1)
            summary=summarize(report)
            self.assertLess(summary["gradient_sum_error"],1e-5)
            report["interventions"][0]["nll_sum"] += 2
            with self.assertRaisesRegex(ValueError,"ablation ratio"):
                summarize(report)


if __name__=="__main__":
    unittest.main()
