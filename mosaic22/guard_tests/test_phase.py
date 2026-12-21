"""Run python -B test_phase.py path/to/ops to check phase-aware dispatch."""
from pathlib import Path
import sys
import unittest
import hashlib

ops=Path(sys.argv.pop(1)) if __name__=='__main__' and len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'ops'
sys.path.insert(0,str(ops.resolve()))
import guard
import test_queue

class Phase(unittest.TestCase):
    def test_phase(self):
        params=dict(required_tokens=129,timeout_s=180,tasks=3,remaining_s=1000,fixed_s=50,phase_bind='paired_decode_v1')
        phase=dict(measured_ttft_s=4,warmup_s=8,observed_decode_s=6,observed_decode_steps=8)
        arm=dict(ttft_s=2.,decode_s=3.,decoded_tokens=8)
        row=dict(stop='pilot_cap',elapsed_s=19,tokens=9,phase_budget=phase,reference=arm,**arm)
        self.assertAlmostEqual(guard.early_reject(row,**params),50+3*(13+6*16))
        self.assertRaises(RuntimeError,guard.early_reject,row,**dict(params,remaining_s=376))
        for bad in [dict(observed_decode_steps=9),dict(observed_decode_s=0),dict(warmup_s=-1),
                    dict(measured_ttft_s=20),dict(observed_decode_s=float('nan'))]:
            self.assertRaises(RuntimeError,guard.early_reject,dict(row,phase_budget={**phase,**bad}),**params)
        slow=dict(measured_ttft_s=27,warmup_s=0,observed_decode_s=54,observed_decode_steps=2)
        self.assertRaises(RuntimeError,guard.early_reject,dict(row,elapsed_s=81,tokens=3,phase_budget=slow),**params)

class Boundary(test_queue.QueueTests):
    def test_bounded(self):
        for name,options,expected in [('ok',{},'complete'),('time',dict(stop='timeout'),'stopped'),
                                      ('shorter',dict(tokens=3),'stopped'),('nomatch',dict(token_match=False),'stopped')]:
            plan=self.plan(name,[self.case(0,**options)],stage='bounded',planned_tasks=1)
            _,terminal,calls=self.execute(*plan)
            self.assertEqual((terminal['status'],calls),(expected,['task0']))
    def test_reject_change(self):
        phase=dict(measured_ttft_s=.01,warmup_s=.01,observed_decode_s=.01,observed_decode_steps=8)
        arm=dict(ttft_s=.005,decode_s=.005,decoded_tokens=8)
        plan=self.plan('probe',[self.case(0,stop='pilot_cap',tokens=9,elapsed_s=.04,phase_budget=phase,reference=arm,**arm)],
                       phase_bind='paired_decode_v1')
        _,terminal,_=self.execute(*plan)
        self.assertEqual(terminal['status'],'complete')
        f=self.root/'queue/probe/terminal.json'
        prior=dict(terminal=str(f.relative_to(self.root)),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        _,terminal,calls=self.execute(*self.plan('mismatch',[self.case(i) for i in range(3)],stage='pilot',prior=prior))
        self.assertEqual((terminal['status'],calls),('stopped',[]))
        self.assertIn('Phase binding',terminal['reason'])

if __name__=='__main__':
    unittest.main(verbosity=2)
