"""Cross-version negative control. A prior marked complete must still be re-evaluated."""
import sys
import hashlib
import unittest
from pathlib import Path

ops=Path(sys.argv.pop(1)) if __name__=='__main__' and len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'ops'
sys.path.insert(0,str(ops.resolve()))
from test_queue import QueueTests,write_json,TOKENS

class ArmCap(unittest.TestCase):
    setUp=QueueTests.setUp
    case=QueueTests.case
    plan=QueueTests.plan
    execute=QueueTests.execute
    def record(self,i,full=False,slow=True):
        steps=128 if full else 8
        scale=steps/8
        a,b=3.2*scale,(6 if slow else 3)*scale
        def arm(t):
            return dict(decoded_tokens=steps,ttft_s=.5,decode_s=t,output_ids=[4]*(steps+1))
        return self.case(i,stop='fixed' if full else 'pilot_cap',tokens=steps+1,elapsed_s=a+b+6,
                         wall_s=a+b+6,token_match=True,output_token_sha256=TOKENS,
                         warmup_s=5.,reference=dict(arm(a),stop='fixed'),**arm(b),
                         phase_budget=dict(measured_ttft_s=1.,warmup_s=5.,observed_decode_steps=steps,
                                           observed_decode_s=a+b))
    def settings(self):
        return dict(timeout_s=180,series_s=1200,required_tokens=129,phase_bind='paired_decode_v1')
    def test_short(self):
        for slow,expected in [(False,'complete'),(True,'stopped')]:
            with self.subTest(slow=slow):
                plan=self.plan('early'+str(slow),[self.record(0,slow=slow)],**self.settings())
                _,term,calls=self.execute(*plan)
                self.assertEqual((term['status'],calls),(expected,['task0']),term)
                if slow:
                    _,again,calls2=self.execute(*plan)
                    self.assertEqual((again,calls2),(term,calls))
    def test_previous_short_on_launch_and_resume(self):
        # Fabricate a pre-fix, otherwise bound, completed short receipt.
        for resume in (False,True):
            for slow in (False,True):
                with self.subTest(resume=resume,slow=slow):
                    tag=str(int(resume))+str(int(slow))
                    old=self.root/'queue'/('old'+tag)
                    old.mkdir(parents=True)
                    old_sha=hashlib.sha256(tag.encode()).hexdigest()
                    sha=write_json(old/'case-00000.json',dict(plan_sha256=old_sha,row=self.record(0,slow=slow)))
                    before=dict(self.base,**self.settings(),status='complete',plan_sha256=old_sha,
                                package_id=old.name,receipts=[sha],missing=[])
                    prev=old/'terminal.json'
                    prior=dict(terminal=str(prev.relative_to(self.root)),sha256=write_json(prev,before))
                    cases=[self.record(i,full=True,slow=False) for i in range(3)]
                    plan=self.plan('pilot'+tag,cases,stage='pilot',prior=prior,**self.settings())
                    if resume:
                        path=self.root/'queue'/plan[0].stem
                        path.mkdir(parents=True)
                        write_json(path/'case-00000.json',dict(plan_sha256=plan[1],row=cases[0]))
                    _,term,calls=self.execute(*plan)
                    self.assertEqual((term['status'],len(calls)),('stopped',0) if slow else ('complete',3-int(resume)),term)

if __name__=='__main__':
    unittest.main(verbosity=2)
