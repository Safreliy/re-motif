"""Public synthetic chain checkpoints. Run with PYTHONPATH=mosaic22/ops, no GPU."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json

import run_chain
from queue_runner import atomic, hashed_bytes


class ResumeCoverage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        self.spec = root/'chain.json'
        self.state = root/'chain-state.json'
        runner = root/'mock.py'
        runner.write_text('raise RuntimeError("no dispatch expected")',encoding='utf-8')
        entries = []
        for name in ('caseA', 'caseB'):
            plan = root/(name+'.json')
            atomic(plan,dict(package_id=name, tasks=[dict(case_id=item, mode='main') for item in ('one','two')]))
            entries.append(dict(package_id=name,manifest=plan.name,runner=runner.name,
                                manifest_sha256=hashed_bytes(plan)[1],runner_sha256=hashed_bytes(runner)[1],
                                min_start_s=300,process_timeout_s=900))
        atomic(self.spec,dict(runs=entries, q_phase='generation', budget_s=8400))
        self.digest = hashed_bytes(self.spec)[1]
        atomic(self.state,dict(chain_sha256=self.digest,started_utc='synthetic',deadline=100000,
                               results=[],status='active',current='caseA'))
        folder = root/'queue'/'caseA'
        folder.mkdir(parents=True)
        self.receipt = folder/'case-00000.json'
        atomic(self.receipt,dict(plan_sha256=entries[0]['manifest_sha256'],row=dict(case_id='one',stop='eos')))

    def verify(self, now):
        with patch.object(run_chain.time,'time',return_value=now), patch.object(run_chain.subprocess,'run') as child:
            run_chain.run(self.root,self.spec,self.digest)
            before = self.state.read_bytes()
            run_chain.run(self.root,self.spec,self.digest)
            child.assert_not_called()
        self.assertEqual(self.state.read_bytes(),before)
        state = json.loads(before)
        self.assertEqual(state['deadline'],100000)
        entries = state['results'] + state.get('omissions',[])
        self.assertEqual([item['package_id'] for item in entries],['caseA','caseB'])
        self.assertEqual(entries[0]['missing_case_ids'],['two'])
        self.assertEqual(entries[0]['partial_case_sha256'],{'one':hashed_bytes(self.receipt)[1]})
        self.assertEqual(entries[1]['missing_case_ids'],['one','two'])

    def test_expired_after_partial(self):
        self.verify(100000)

    def test_operator_stop_after_partial(self):
        (self.root/'NO_NEW_TASKS').touch()
        self.verify(99900)


if __name__ == '__main__':
    unittest.main()
