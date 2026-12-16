import json
from pathlib import Path
import unittest

if __package__:
    from .compare_matched import interpolate, structure
else:
    from compare_matched import interpolate, structure


class MatchedChecks(unittest.TestCase):
    def test_interpolate(self):
        rows = [dict(event="dev",train_s=t,docs=[dict(nll_sum=x,n_tokens=4,id=0)])
                for t,x in ((1,10),(3,6))]
        self.assertEqual(interpolate(rows,2)[0]["nll_sum"],8)
        self.assertEqual(interpolate(rows,3)[0]["nll_sum"],6)
        with self.assertRaises(ValueError):
            interpolate(rows,4)

    def test_planned_graph(self):
        for plan in json.loads(Path(__file__).with_name("matched_b.json").read_text()):
            rows = [dict(event="evolution", events=[
                dict(step=i,op="op",active=len(set(g)),after=g,src=a,dst=b,moved=m)])
                    for i,(a,b,m,g) in enumerate(plan["history"])]
            states = structure((rows,rows),plan)["states"]
            self.assertEqual(len(states),6)
            self.assertFalse(any(x["canonical_diff"] or x["frequency_diff"] for x in states))
            rows[0]["events"][0]["dst"] = -1
            with self.assertRaisesRegex(ValueError,"incorrect random trace"):
                structure((rows,rows),plan)


if __name__ == "__main__":
    unittest.main()
