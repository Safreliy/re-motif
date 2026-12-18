from math import exp
import unittest
from report.ledger import score
from report.maps import check, render


class Audit(unittest.TestCase):
    def test_window_rates(self):
        from report.paired import window_rates
        points = [dict(step=k,seconds=t) for k,t in [(1,.1),(512,50),(1024,110),(1050,111)]]
        self.assertEqual(window_rates(points),[83886,69905])
        with self.assertRaises(ValueError):
            window_rates(points[2:])
        with self.assertRaises(ValueError):
            window_rates(points[:2]+[dict(step=1024,seconds=50)])

    def test_weighted(self):
        dev = dict(nll_sum=7, tokens=4, ppl=exp(7/4), docs=[
            dict(doc_id=1, nll_sum=1, tokens=1), dict(doc_id=2, nll_sum=6, tokens=3)])
        self.assertAlmostEqual(score(dev), exp(7/4))
        with self.assertRaises(ValueError):
            score(dict(dev, ppl=(exp(1)+exp(2))/2))
        dev["docs"][1]["doc_id"] = 1
        with self.assertRaises(ValueError):
            score(dev)

    def test_matrix(self):
        info = dict(tile=1024, width=1024, counts=[6]*3,
                    maps=[[[i%6, (i+i//6)%6, (i+2*(i//6))%6]] for i in range(12)],
                    refs={r:[2]*6 for r in "GUD"}, active_bank=18874368, expanded_bank=37748736)
        self.assertIn("&lt;x&gt;", render(info,"<x>"))
        info["maps"][0][0][1] = 1
        with self.assertRaises(ValueError):
            check(info)

    def test_frontier(self):
        from report.chart import frontier, plot
        rs = [dict(seconds=t,dev_ppl=p) for t,p in [(1,3),(1,4),(2,2),(2,3),(3,2),(2,2)]]
        self.assertEqual(frontier(rs),[rs[0],rs[2],rs[5]])
        self.assertIn("&lt;tag&gt;",plot({"<tag>":[(1,2)]},"x"))

    def test_budget(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from report.selection import budgets
        row = dict(run="n",seed=180701,status="complete",steps=8192,target_seconds=0,
                   params=73425920,variant="narrow",graph=False,probe_a=False)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"selection.csv"
            p.write_text("run,variant,seed,steps,graph,params,axis,cap,low,high,interpolated,nll,ppl\n"
                         f"n,narrow,180701,8192,False,73425920,seconds,420,400,440,True,3,{exp(3)}\n")
            self.assertEqual(len(budgets(p,[row])),1)
            for field in (dict(seed=180711),dict(probe_a=True),dict(status="partial")):
                with self.assertRaises(ValueError):
                    budgets(p,[dict(row,**field)])

    def test_sweep_interpolation(self):
        from report.widths import estimate, per_token
        self.assertAlmostEqual(estimate(20,40,30,100,25),50)
        with self.assertRaises(ValueError):
            estimate(20,40,50,100,25)
        self.assertEqual(per_token(1024)-per_token(512),113246208)

    def test_rank_replay(self):
        from report.ranking import at_time
        points = [(3072,350.,4.),(4096,450.,3.)]
        self.assertAlmostEqual(at_time(points)['nll'],3.3)
        with self.assertRaises(ValueError):
            at_time(points,451)

    def test_signed_chart(self):
        from report.chart import axes,plot
        self.assertLess(axes([-2,1])[0],-2)
        svg = plot({'gate':[(1,-2),(2,1)]},'step',ylabel='change')
        self.assertIn('stroke-dasharray',svg)
        self.assertIn('change -2.0000',svg)

    def test_thresholds(self):
        from report.paired import thresholds
        txt = thresholds(dict(rows=[dict(delta_pct=-5,ppl_base=20,ppl_candidate=19,lo_pct=-6,hi_pct=-4)]))
        self.assertIn('5% порог входит',txt)
        self.assertIn('10% весь интервал выше',txt)

    def test_abba_primary_is_separate(self):
        from report.graph import trained
        from report.build import table
        rows = [dict(run=run,mode='decode',batch='1',path='det_eager',variant=v,
                     median_ms='1',mad_ms='.1',tok_s=str(speed),peak_bytes='1024',prepare_s='0',kv_s='.01')
                for run,rate in [('db_pair12',120),('db_pair',95)]
                for v,speed in [('narrow',100),('width_bank:w640',rate)]]
        primary,spread = trained(rows,table).split('Разброс по обученным парам')
        self.assertIn('-5.00%',primary)
        self.assertNotIn('+20.00%',primary)
        self.assertIn('+20.00%',spread)
