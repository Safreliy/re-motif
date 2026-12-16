import math
import unittest
if __package__:
    from .campaign import roster
    from .thresholds import thresholds
else:
    from campaign import roster
    from thresholds import thresholds


class Decisions(unittest.TestCase):
    def test_roster(self):
        with self.assertRaises(ValueError):
            roster(None)
        plan = roster('c_fixed')
        self.assertEqual(len(plan),138)
        self.assertEqual(sum(k.startswith('wall_') for k in plan),42)
        self.assertEqual(sum(k.startswith('large_') for k in plan),12)
        self.assertEqual(plan['wall_c_fixed_163'],('c_fixed',163,48))
        self.assertNotIn('large_tied_101',plan)
        self.assertNotIn('wall_c_slow_101',plan)

    def test_thresholds(self):
        x = dict(delta_nll=math.log(.96),seed_ci_pct=[-5,-3.1],doc_ci_pct=[-6,-2],
                 pairs=[dict(speed_ratio=1.25)]*6,speed_ratio=1.25)
        self.assertEqual(thresholds(x,.8,'wide',0)[1:],['устойчиво','—','устойчиво'])
        self.assertEqual(thresholds(x,.800001,'wide',0)[1],'нет')
        self.assertEqual(thresholds(x,1,'narrow',48)[2],'по точке')
        self.assertEqual(thresholds(x,1.00001,'narrow',48)[2],'разный размер')
        x['pairs'] = [dict(speed_ratio=v) for v in (.9,1.6)*3]
        x['speed_ratio'] = 1.2
        self.assertEqual(thresholds(x,1,'flat_both',0)[3],'по точке')
        x['delta_nll'] = math.log(1.031)
        self.assertEqual(thresholds(x,.8,'wide',0)[1:],['нет','—','нет'])
