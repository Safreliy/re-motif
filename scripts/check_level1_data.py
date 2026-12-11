from __future__ import annotations
import json
from pathlib import Path
from nsgraph.data import load_manifest, EpisodeSampler, level1_budget_matched_baselines, load_placement_manifest

root = Path('artifacts/splits/level1_smoke')
m = load_manifest(str(root/'split_manifest.json'))
pm = load_placement_manifest(json.loads((root/'placement_manifest.json').read_text()))
# basic invariants
assert m.task_meta['primary_h1_cell'] == 'joint_new_program_new_placement'
assert m.task_meta['eval_steps'] == [0,1,5,10,20]
assert m.task_meta['primary_support'] == 32
# no overlap
splits = m.program_splits
all_ids = splits['train'] + splits['validation'] + splits['test'] + splits['ood_depth_test']
assert len(all_ids) == len(set(all_ids))
# paired determinism
s1 = EpisodeSampler(m, seed=0)
s2 = EpisodeSampler(m, seed=0)
cell='joint_new_program_new_placement'
pid = splits['test'][0]
pl = m.placement_splits['new'][0]
e1=s1.sample_episode(cell=cell, task_id=pid, placement_id=pl, support_size=32, index=0)
e2=s2.sample_episode(cell=cell, task_id=pid, placement_id=pl, support_size=32, index=0)
assert (e1.support_x==e2.support_x).all()
assert (e1.query_y==e2.query_y).all()
# different index changes data
e3=s1.sample_episode(cell=cell, task_id=pid, placement_id=pl, support_size=32, index=1)
assert not (e1.query_x==e3.query_x).all()
# placement conversion
p = pm['grid_2x4_q3_s0'].to_model_placement(closed=False)
assert len(p.occurrences) == 8
assert len(p.readouts) == 4
pc = pm['grid_2x4_q3_s0_closed'].to_model_placement(closed=True)
# closed has encoder inputs and chain routes
assert any((-1,0) in v for v in pc.incoming.values())
# baselines
b=level1_budget_matched_baselines()
assert any(x['name']=='shared_open_boundary' for x in b['baselines'])
print('ok')
