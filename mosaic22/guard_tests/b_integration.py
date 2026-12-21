"""B short and full pilots, synthetic CPU target with real open requests.

Run against merged sources from the project root:
PYTHONPATH=.:mosaic22/ops python -B mosaic22/guard_tests/b_integration.py \
    scratch/pilot scratch/qpilot/requests.jsonl mosaic22/protocol.json mosaic22/profile/nvrtc_qmv.py
Only the plan and worker functions run. There is no model load or external process.
"""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import queue_runner as queue
from mosaic22.b_confirm import worker, plan
from mosaic22.draft.verify import Frame


class Synthetic:
    def prefill(self, prompt):
        return Frame([1], None, 0)

    def ids(self, logits):
        return [logits]

    def forward(self, block, state):
        state[0] += 1
        return Frame(state, None, 248046 if state[0] == 5 else state[0])


def exercise(case, config):
    worker.validate_case(case, config)
    if case['stage']=='pilot':
        bad = deepcopy(case)
        bad['admission_evidence'][0]['observed_arms'][0]['wall_s'] = 860
        try:
            worker.validate_case(bad, config)
        except ValueError:
            pass
        else:
            raise AssertionError('Changed prior accepted')

    t = 0.
    def tick():
        nonlocal t
        t += .001
        return t

    torch = SimpleNamespace(cuda=SimpleNamespace(reset_peak_memory_stats=lambda:None))
    with patch.object(worker,'perf_counter',tick), patch('mosaic22.draft.verify.perf_counter',tick):
        row = worker.run_case(case, config, None, Synthetic(), SimpleNamespace(telemetry=lambda:None),
                              torch, None, SimpleNamespace(mj=lambda:None), lambda m,v:nullcontext())
    row['wall_s'] = row['elapsed_s']
    assert [a['arm'] for a in row['observed_arms']]==case['order']
    assert row['token_match']
    if case['test_mode']=='real_eos':
        assert row['observed_real_eos'] and row['stop']=='eos' and row['tokens']==5
    else:
        assert row['tokens']==case['steps']+1
    return row


def verify_package(root, package, cmd, config, previous):
    if previous:
        cmd += ['--prior-terminal',str(previous)]
    with patch.object(sys,'argv',cmd):
        plan.main()
    path = root/(package+'.json')
    p = queue.load(path)
    queue.validate(p)
    digest = plan.sha(path)
    directory = root/'queue'/package
    directory.mkdir(parents=True)
    if previous:
        assert len(queue.prior_rows(root,p,'short'))==1
    hashes = []
    for i,case in enumerate(p['tasks']):
        row = exercise(case,config)
        queue.ensure_result(row,case,p)
        if p['stage']=='short' and p['mode']=='fixed':
            # A single slow arm may exceed its cap despite acceptable ABBA time.
            slow = deepcopy(row)
            arm = slow['observed_arms'][0]
            arm.update(decode_s=case['arm_timeout_s']/8+1,wall_s=case['arm_timeout_s']/8+2)
            slow['wall_s'] = slow['elapsed_s'] = arm['wall_s'] + 10
            try:
                queue.ensure_result(slow,case,p)
            except RuntimeError as err:
                if 'per-arm bound' not in str(err):
                    raise
            else:
                raise AssertionError('Queue missed a single slow arm')
        queue.early_reject(row,phase_bind=p['phase_bind'],**queue.series_budget(p,3000,90))
        f = directory/queue.case_name(i)
        queue.atomic(f,dict(row=row,plan_sha256=digest))
        hashes.append(plan.sha(f))
    rows = queue.replay(directory,p,digest)
    assert len(rows)==len(p['tasks'])
    if previous:
        queue.admit(rows,**queue.series_budget(p,3000,90))
    terminal = directory/'terminal.json'
    keys = ('profile_sha256','stage','package_id','required_tokens','protocol_sha256',
            'timeout_s','mode','require_match','phase_bind','arm_timeout_s')
    receipt = {k:p[k] for k in keys}
    queue.atomic(terminal,dict(**receipt,status='complete',plan_sha256=digest,receipts=hashes,missing=[]))
    return terminal


def check(sources, requests, base, nvrtc):
    if not __debug__:
        raise RuntimeError('Assertions required')
    lock = Path(plan.__file__).with_name('protocol.json')
    assert plan.sha(lock)=='2c4c4a421bbf759d8a257d2180fd6407e5f1d0bbbcc8a674eabd67c2fa1f8ec4'
    config = queue.load(lock)
    with tempfile.TemporaryDirectory(dir=Path('scratch').resolve()) as tmp:
        root = Path(tmp)
        proof,profile = root/'proof.json',root/'profile.json'
        proof.write_text('{}',encoding='utf8')
        profile.write_text('{}',encoding='utf8')
        for context in (256,2048,8192,'eos'):
            previous = None
            for stage in ('short','pilot'):
                cmd = ['plan','--profile',str(profile),'--proof',str(proof),'--protocol',base,
                       '--b-protocol',str(lock),'--nvrtc',nvrtc,'--stage',stage,
                       '--series-s','3000','--out',str(root)]
                name = 'eos' if context=='eos' else f'fixed-{context}'
                if context=='eos':
                    cmd += ['--mode','real_eos','--q-open',requests]
                else:
                    cmd += ['--context',str(context),'--source-dir',sources]
                package = f'B-FUSED-CONF-01-{name}-{stage}'
                previous = verify_package(root,package,cmd,config,previous)
    print('8 manifests, 16 synthetic cases with replay, 12 prior and 3 arm refusals passed')


if __name__=='__main__':
    check(*sys.argv[1:])
