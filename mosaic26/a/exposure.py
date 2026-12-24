"""Per-wave final-cal route exposure. No alignment assumed across initializations."""
import json
from pathlib import Path
import sys
from collections import Counter
from statistics import mean
from .series import run
from .ledger import audit


def summarize(log,frozen,*,expected_steps=16000):
    row = run(log,frozen,expected_steps=expected_steps)
    detail = audit(log,json.loads(frozen.read_text()))
    edges = detail['edges']
    n = detail['cal_bytes']
    layers = row['config']['layers']
    assert len(edges)==12*layers
    wave = []
    for step in sorted({v['step'] for v in edges}):
        picked = [e for e in edges if e['step']==step]
        assert len(picked)==3*layers
        wave.append(dict(step=step,tree=sum(e['tree_node'] is not None for e in picked),
                         mean_route_fraction=mean(e['cal_tokens']/n for e in picked)))
    by_layer = []
    for layer in range(layers):
        picked = [e for e in edges if e['layer']==layer]
        histogram = Counter(e['consumer'] for e in picked)
        groups = Counter(e['group'] for e in picked)
        by_layer.append(dict(layer=layer,consumer_counts=[histogram[i] for i in range(4)],
                             group_counts=[groups[i] for i in range(12)],
                             route_fraction=mean(e['cal_tokens']/n for e in picked)))
    return dict(seed=row['seed'],config=row['config'],log_sha=row['log_sha'],
                checkpoint_sha=row['checkpoint_sha'],final_cal=row['curve'][expected_steps],
                consumers=row['distinct_consumers'],tree=row['tree_selected'],
                tree_by_level=[sum(e['tree_node']==i for e in edges) for i in range(row['config']['depth'])],
                kept=row['stage_top'],unseen=row['unseen'],selection_frequency=row['active_contrasts_per_byte'],
                min_hits=row['min_hits'],max_hits=row['max_hits'],waves=wave,layers=by_layer)


if __name__=='__main__':
    out = [summarize(Path(log),Path(sys.argv[1])) for log in sys.argv[2:]]
    assert len({r['log_sha'] for r in out})==len(out)
    print(json.dumps(out,separators=(',',':'),allow_nan=False))
