"""Check all source-only blocks and fail closed on a changed support."""
from pathlib import Path
import json
import sys
import graph_fold


def verify(root):
    tasks = json.loads((root/'manifest.json').read_text())['tasks']
    path = root/'source_fold.json'
    plan = graph_fold.read_plan(tasks,path)
    donors = [set(b['donors']) for b in plan['blocks']]
    assert all(len(a&b)==6 for a in donors for b in donors if a!=b)
    assert sorted(t for b in plan['blocks'] for t in b['recipients'])==[f'c{i:02}' for i in range(10)]
    tasks['c00']['support']['0'][0][0] = plan['tasks']['c00']['query'][0][0]
    try:
        graph_fold.read_plan(tasks,path)
    except AssertionError:
        print('5 pairs, 8 donors per pair, 6 shared. Changed support rejected.')
    else:
        raise ValueError('altered support accepted')


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'docs'/'mosaic4')
