import math
import unittest

if __package__:
    from .pair_evolution import compare, interventions
else:
    from pair_evolution import compare, interventions


class PairChecks(unittest.TestCase):
    def test_document_pairing(self):
        def docs(loss):
            return [dict(id=0, n_tokens=1, nll_sum=loss), dict(id=1, n_tokens=3, nll_sum=3*loss)]
        pairs = [dict(_docs=[docs(1.),docs(2.)]),dict(_docs=[docs(1.),docs(1.)])]
        result = compare(pairs,1)
        self.assertAlmostEqual(result["ratio"], math.exp(-.5))
        self.assertEqual(result["doc_interval"], [math.exp(-.5)]*2)
        pairs[1]["_docs"][0].reverse()
        with self.assertRaisesRegex(ValueError, "unpaired documents"):
            compare(pairs,1)

    def test_surviving_pair(self):
        def score(loss):
            return dict(n_tokens=1,nll_sum=loss,ppl=math.exp(loss),
                        docs=[dict(id=0,n_tokens=1,nll_sum=loss)])
        h = dict(final_ids={1:"x",2:"y"},counts=[0,1,2],
                 events=[dict(op="split",parent_ids=["x"],child_id="y",src=1,dst=2,step=5)])
        p = dict(step=5,parent="x",clone="y",weight_cos=.5,best_retie_delta_nll=1)
        for k,n in (("parent_only",2),("clone_only",1),("swap",3)):
            p[k] = dict(**score(1+n),changed_calls=n,delta_nll=n)
        payload = dict(split="dev",bf16=False,baseline=score(1),surviving_pairs=[p])
        self.assertEqual(interventions(payload,h)[0]["best_retie_pct"],100*math.expm1(1))
        p["swap"]["changed_calls"] = 1
        with self.assertRaisesRegex(ValueError, "swap"):
            interventions(payload,h)
        payload["surviving_pairs"].clear()
        with self.assertRaisesRegex(ValueError, "missing surviving pairs"):
            interventions(payload,h)


if __name__ == "__main__":
    unittest.main()
