"""Exercise the real main dispatcher against immutable open pilots and synthetic jobs.
PYTHONPATH=.:mosaic22/ops:mosaic22/audit python -B mosaic22/guard_tests/e02_queue.py mosaic22/results
"""
from pathlib import Path
import tempfile
import shutil
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

from mosaic22.external import e02_main as m
import queue_runner as q
from e02_fixture import fixture, dump
from replay_a import token_sha
from check_s import require


def exercise(pilots, layer, mode, evidence, sizing):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        source = pilots/f'E-02-L{layer}-open-pilot'/'pilot'
        prior = root/'queue'/f'E-02-L{layer}-pilot'
        shutil.copytree(source,prior)
        families = m.family_index(fixture(root))
        minimum = m.floor_from_pilot(prior/'terminal.json',evidence,layer)
        plan = m.build_plan(layer,families,sizing,'0'*64,'synthetic',minimum,'1'*64)
        digest = dump(root/'manifest.json',plan)
        q.validate(plan)
        package = root/'queue'/plan['package_id']
        package.mkdir()
        def fake(task, limit):
            ix = task['ordinal']
            row = q.load(prior/q.case_name(ix%3))['row']
            ids = m.eval_ids(root,families[task['family']])
            row.update(case_id=task['case_id'],input_sha256=token_sha(ids),token_sha256=token_sha(ids),
                       output_token_sha256=token_sha(ids[1:]),ordinal=ix+1)
            if mode=='bad-digest' and ix==1:
                row['preparation']['codec_data_sha256']['q4_0']='0'*64
            if mode in ('timeout','oom') and ix==1:
                row['stop']=mode
            return row
        if mode in ('resume','bad-resume'):
            row = fake(plan['tasks'][0],180)
            if mode=='bad-resume':
                row['preparation']['shared']['repair_tensors']['up']['sha256']='0'*64
            q.atomic(package/q.case_name(0),dict(plan_sha256=digest,row=row))
        with patch.object(q,'Worker') as worker, patch.object(q,'check_free_vram') as vram, \
             patch.object(q,'check_free_host_memory') as memory, \
             patch.object(q.shutil,'disk_usage',return_value=SimpleNamespace(free=q.FLOOR_BYTES+1)), \
             patch.object(q.time,'time',return_value=100000):
            worker.return_value.request.side_effect=fake
            worker.return_value.proc.pid=1
            status=q.run(root,package,plan,digest,107200)
            require(status==q.run(root,package,plan,digest,107200),'unstable terminal')
            actual=worker.return_value.request.call_count
            required={'good':18,'resume':17,'bad-resume':0,'timeout':2,'oom':2,'bad-digest':2}[mode]
            require(actual==required,'receipt dispatch count')
            require(status==('complete' if mode in ('good','resume') else 'stopped'),'guard')
            if actual:
                vram.assert_called_once_with(package,minimum)
                memory.assert_called_once_with(package,2**31)
                require(len(q.load(package/'terminal.json')['missing'])==(0 if status=='complete' else 16),'omissions')
            require(q.load(package/'owner.json')['deadline']==107200,'deadline')


if __name__=='__main__':
    sizing=m.estimate(Path(m.__file__).with_name('e02-sizing-open.json'))
    for layer in (0,20,39):
        for mode in ('good','resume','bad-resume','timeout','oom','bad-digest'):
            exercise(Path(sys.argv[1]),layer,mode,sizing['pilot_evidence_by_layer'][str(layer)],sizing)
    print('18 synthetic queue checks passed')
