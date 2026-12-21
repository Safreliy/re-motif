"""Call B-02 builders with CPU-only synthetic receipts and real public prefix bindings."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys
import queue_runner as q
from mosaic22.b_unpack import micro_plan, timing_plan
from mosaic22.b_unpack.worker import KERNEL_SHA, validate_case
from mosaic22.c_spec.drift_plan import sha, write


def call(module,args):
    with patch.object(sys,'argv',[module.__name__,*map(str,args)]), redirect_stdout(io.StringIO()):
        module.main()


def check(tmp,src,protocol,prefixes,requests):
    m=tmp/'micro-case.json'
    t=tmp/'micro-terminal.json'
    prior=tmp/'terminal.json'
    lock=tmp/'unpack.json'
    lock.write_bytes((src/'b_unpack/protocol.json').read_bytes())
    spec=src/'b_confirm/protocol.json'
    base=json.loads(spec.read_bytes())
    for name in ('proof.json','profile.json'):
        write(tmp/name,{'fixture':True})
    common=['--out',tmp,'--proof',tmp/'proof.json','--profile',tmp/'profile.json','--protocol',protocol,
            '--deploy-relative','B02-audit','--unpack-lock',lock]
    call(micro_plan,common)
    plan=json.loads((tmp/'manifest.json').read_bytes())
    q.validate(plan)
    assert (plan['startup_s'],plan['timeout_s'],plan['series_s'])==(120,180,330)
    receipt=dict(candidate=json.loads(lock.read_bytes())['id'],stop='fixed',numerical_pass=True,
                 kernel_sha256=KERNEL_SHA,input_sha256=sha(lock))
    plan_sha=sha(tmp/'manifest.json')
    write(m,dict(row=receipt,plan_sha256=plan_sha))
    terminal=dict(stage='bounded',package_id=plan['package_id'],status='complete',receipts=[sha(m)],plan_sha256=plan_sha)
    write(t,terminal)
    for context in (256,2048,8192,None):
        args=[*common,'--micro-case',m,'--micro-terminal',t,'--b-profile-lock',spec,'--series-s','3600']
        args+=['--context',context,'--source-dir',prefixes] if context else ['--mode','real_eos','--q-open',requests]
        for stage in ('short','pilot'):
            out=tmp/f'{context}-{stage}'
            args[1]=out
            call(timing_plan,args+['--stage',stage]+(['--prior-terminal',prior] if stage=='pilot' else []))
            raw=out/'manifest.json'
            p=json.loads(raw.read_bytes())
            q.validate(p)
            assert len(p['tasks'])==(1 if stage=='short' else 3)
            for task in p['tasks']:
                validate_case(task,base)
            if stage=='short':
                task=p['tasks'][0]
                arms=[dict(arm=a,wall_s=2.,decode_s=1.,decoded_tokens=task['steps']) for a in task['order']]
                row=dict(candidate=receipt['candidate'],observed_arms=arms,elapsed_s=10.,tokens=task['steps']+1,
                         observed_real_eos=False,token_match=True,stop='pilot_cap')
                prior=out/'terminal.json'
                case=write(out/'case-00000.json',dict(row=row,plan_sha256=sha(raw)))
                write(prior,dict(package_id=p['package_id'],profile_sha256=p['profile_sha256'],stage=stage,
                                 status='complete',receipts=[case],plan_sha256=sha(raw)))
            print(context or 'eos',stage,p['arm_timeout_s'],p['timeout_s'])
    for mutation in (dict(status='stopped'),dict(receipts=['0'*64]),dict(package_id='B-CONF-01')):
        t.write_text(json.dumps({**terminal,**mutation}))
        try:
            call(timing_plan,args+['--stage','short'])
        except ValueError:
            continue
        raise AssertionError(mutation)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp),*map(Path,sys.argv[1:]))
