"""Replay the released pilot and bounded priors with synthetic main jobs, no model load."""
from pathlib import Path
import tempfile
import json
import sys
import shutil
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import queue_runner as q
from mosaic22.q_open.test_main_runner import fixture
from mosaic22.q_open.main_plan import schedule, jobs_for, build_plan
from mosaic22.model.runtime import token_sha

source = Path(sys.argv.pop(1))


class Integration(unittest.TestCase):
    def make(self, arm, domain, nll):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        name = f'{arm}-{domain}'
        prior = source / ('Q-open-nll-receipts' if nll else 'Q-open-pilot-receipts') / name
        raw, digest = q.hashed_bytes(prior / 'terminal.json')
        terminal = json.loads(raw)
        folder = root / 'queue' / terminal['package_id']
        folder.mkdir(parents=True)
        for f in prior.glob('*.json'):
            shutil.copyfile(f,folder/f.name)
        phase = 'reference_nll' if nll else 'generation'
        rows, refs = fixture()
        for i, ref in enumerate(refs.values()):
            ids = [42] * (1+i%24)
            ref.update(target_ids=ids, target_sha256=token_sha(ids),
                       combined_sha256=token_sha(rows[ref['case_id']]['input_ids']+ids))
        tasks = jobs_for(rows, arm, domain, phase, refs if nll else None)
        plan = build_plan(arm,domain,phase,tasks,'fixture',terminal['profile_sha256'],digest,
                          'b'*64,'c'*64,'d'*64 if nll else None)
        if nll:
            dest = root/plan['prior']['manifest']
            dest.parent.mkdir()
            shutil.copyfile(source/'Q-open-NLL-audit'/dest.name,dest)
        q.validate(plan)
        package = root/'queue'/plan['package_id']
        package.mkdir()
        return root,package,plan

    @staticmethod
    def output(task,*_):
        row = dict(case_id=task['case_id'],input_sha256=task['input_sha256'],tokens=2,elapsed_s=2,
                   output_token_sha256=token_sha([19,248046]),stop='eos')
        if task['mode']=='nll':
            row.update(tokens=task['scored_tokens'],output_token_sha256=task['target_token_sha256'],
                       combined_sha256=task['combined_sha256'],measurement='fixed_reference_answer_nll',nll_sum=1.,stop='fixed')
        return row

    def execute(self, data, reply=None):
        with patch.object(q,'Worker') as cls, patch.object(q.shutil,'disk_usage',return_value=SimpleNamespace(free=2**40)):
            child=cls.return_value
            child.proc.pid=1
            child.request.side_effect=reply or self.output
            state=q.run(*data,'a'*64,None)
            return state,child.request.call_count

    def test_all(self):
        for arm,domain in schedule():
            for nll in (False,True):
                data=self.make(arm,domain,nll)
                self.assertEqual(self.execute(data),('complete',30))

    def test_resume_and_disk_stop(self):
        for nll in (False,True):
            data=self.make('dp6','sql',nll)
            root,package,plan=data
            row=dict(self.output(plan['tasks'][0]),wall_s=2.)
            q.atomic(package/q.case_name(0),dict(plan_sha256='a'*64,row=row))
            self.assertEqual(self.execute(data),('complete',29))
            data=self.make('dp6','sql',nll)
            (data[0]/'NO_NEW_TASKS').touch()
            self.assertEqual(self.execute(data),('stopped',0))

    def test_prior_swap(self):
        for nll in (False,True):
            data=self.make('shared2001','python',nll)
            data[2]['prior']['sha256']='e'*64
            self.assertEqual(self.execute(data),('stopped',0))

    def test_combined_binding(self):
        for saved in (False,True):
            data=self.make('shared2001','documents',True)
            def altered(task,limit):
                return dict(self.output(task),combined_sha256='0'*64)
            if saved:
                row=dict(altered(data[2]['tasks'][0],180),wall_s=2.)
                q.atomic(data[1]/q.case_name(0),dict(plan_sha256='a'*64,row=row))
            self.assertEqual(self.execute(data,altered),('stopped',0 if saved else 1))

    def test_two_timeouts(self):
        def answer(task,limit):
            if task['case_id'].endswith(('-01','-10')):
                raise TimeoutError()
            return self.output(task)
        data=self.make('dp6','documents',False)
        self.assertEqual(self.execute(data,answer),('stopped',10))
        terminal=json.loads((data[1]/'terminal.json').read_bytes())
        self.assertEqual(len(terminal['missing']),20)
        self.assertEqual(self.execute(data),('stopped',0))

    def test_one_timeout(self):
        def answer(task,limit):
            if task['case_id'].endswith('-29'):
                raise TimeoutError()
            return self.output(task)
        data=self.make('dp6','documents',False)
        self.assertEqual(self.execute(data,answer),('incomplete',30))
        terminal=json.loads((data[1]/'terminal.json').read_bytes())
        self.assertEqual(terminal['timeouts'],['sealed-documents-29'])


if __name__=='__main__':
    unittest.main()
