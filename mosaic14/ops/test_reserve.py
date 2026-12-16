"""Check budget decisions without using any model scores."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import reserve


class Reserve(unittest.TestCase):
    def test_slots(self):
        with TemporaryDirectory() as d:
            out=Path(d)/'sim.json'
            with patch.object(reserve,'OUT',out), patch.object(reserve,'choose',return_value=({},'evo_gradient')):
                reserve.prepare()
            plan=json.loads(out.read_text())
        def run(s):
            return reserve.schedule(plan,.003,s)
        self.assertEqual(run(64),[])
        self.assertEqual(len(run(65)),1)
        self.assertEqual([k for k,v in run(194)],['extra_combo_101','extra_combo_113'])
        self.assertEqual([k for k,v in run(195)],['extra_combo_101','extra_c_balanced_101','extra_c_replay_101'])
        self.assertEqual(run(390)[4][0],'extra_c_replay_113')
        all_jobs=run(9999)
        self.assertEqual(len(all_jobs),24)
        self.assertEqual(all_jobs[-1][0],'extra_b_aligned_163')
        for key,cfg in all_jobs:
            self.assertFalse(cfg['save'])
            if key.startswith('extra_combo'):
                self.assertEqual(cfg['model']['stage_norm'],'layer')
                self.assertEqual(cfg['evolution']['rule'],'gradient')
                self.assertEqual(cfg['lr'],.003)
            else:
                self.assertEqual(cfg['lr'],.0015)


if __name__=='__main__':
    unittest.main()
