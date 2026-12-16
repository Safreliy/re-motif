"""Re-run the unchanged strict scale check in a separate native Windows tree.

Build on the laptop from the archived log bytes. The host copy only verifies
the queue plan in read-only mode. No training code or GPU libraries are used.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import zipfile

def build(out):
    import lr_check
    from campaign import RAW, ROOT
    plan=json.loads((ROOT/'jobs.json').read_text())
    names=list(plan)
    prefix={k:plan[k] for k in names[:names.index('select_scale')+1]}
    with zipfile.ZipFile(out,'x',8) as z:
        for f in ('recheck.py','campaign.py','extend.py'):
            z.write(ROOT.parent/f,'ops/'+f)
        z.write(lr_check.__file__,'lr_check.py')
        z.writestr('ops/plans/jobs.json',json.dumps(prefix,indent=2)+'\n')
        for f in (ROOT/'cfg').glob('large_*_1??.json'):
            z.write(f,'ops/plans/cfg/'+f.name)
        for f in RAW.glob('*_197_*/metrics.jsonl'):
            if f.parent.name in prefix:
                z.write(f,'raw/'+f.parent.name+'/metrics.jsonl')
        z.write(RAW/'scale_selection_gpu.json','raw/scale_selection_gpu.json')

def compare():
    root=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,'-B',str(root/'ops/campaign.py'),'scale'],check=True)
    folder=root/'ops/plans'
    jobs=json.loads((folder/'jobs.json').read_text())
    actual=json.loads(Path('jobs.json').read_text())
    if list(jobs.items())!=list(actual.items()):
        raise ValueError('different execution order or command')
    for name in jobs:
        if name.startswith('large_') and name.endswith(('_101','_113')):
            cfg='cfg/'+name+'.json'
            if json.loads((folder/cfg).read_text())!=json.loads(Path(cfg).read_text()):
                raise ValueError(name)
    print('Exact native verification',len(jobs),hashlib.sha256((folder/'jobs.json').read_bytes()).hexdigest())

if __name__=='__main__':
    if sys.argv[1]=='build':
        build(sys.argv[2])
    elif sys.argv[1]=='compare':
        compare()
