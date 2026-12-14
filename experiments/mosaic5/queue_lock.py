"""Seal the exact Windows runtime used by the final matrix. Run in dispatch cwd."""
import json,hashlib
from pathlib import Path

FILES = ('trainer controls data growth growth_placement model model_controls model_window '
         'model_search queue_runner telemetry_check gpu_graph graph graph_modes library search').split()

def main():
    plan=json.loads(Path('b50.plan').read_bytes())
    assert plan['deterministic'] and len(plan['jobs'])==20
    assert Path('b50.done').exists()
    paths = [f'{f}.py' for f in FILES]+[f'h01/{i:05}.pt' for i in range(10)]
    paths += ['b50/'+j['id']+'.pt' for j in plan['jobs']]
    assert len(set(paths))==len(paths)
    lock={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}
    for p in paths:
        if p.startswith('b50/'):
            assert lock[p]==json.loads(Path(p).with_suffix('.json').read_bytes())['pt_sha']
    result=Path('b50.lock.json')
    if result.exists():
        assert json.loads(result.read_bytes())==lock
    else:
        result.write_text(json.dumps(lock,indent=2,sort_keys=True),encoding='ascii')
if __name__=='__main__':
    main()
