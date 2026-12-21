"""Matched storage D designs. Local energy predicts priority, never network PPL."""
from collections import defaultdict
import math


def choose(rows, energies, quota, adaptive):
    assert len(rows)==len(energies)==40 and 1<=quota<=138
    groups = defaultdict(list)
    ranking = []
    dense = [4]*40
    selected = [[] for _ in rows]
    for i,(r,energy) in enumerate(zip(rows,energies)):
        assert r['layer']==i and len(energy)==256 and min(energy)>=0
        v = r['variants']
        def loss(key):
            return sum(x/max(y,1e-30) for x,y in zip(v[key]['sse'],r['delta'],strict=True))
        up = v['dense5']['bytes']-v['dense4']['bytes']
        assert up == v['dense4']['bytes']-v['dense3']['bytes'] and up>0
        groups[up].append((loss('dense3')-loss('dense4'),loss('dense4')-loss('dense5'),i))
        # Smooth unequal calibration counts to protect unobserved experts.
        mean = sum(energy)/256
        assert mean>0 and math.isfinite(mean)
        gain = max(loss('experts2')-loss('experts3'),0)
        order = sorted(range(256),key=lambda e:(-energy[e],e))
        floor = max(1,quota//2) if adaptive else quota
        selected[i] = order[:floor]
        for e in order[floor:]:
            ranking.append((-(energy[e]/mean+.25)*gain,i,e))
    if adaptive:
        for group in groups.values():
            remaining = set(group)
            while len(remaining)>1:
                cost,_,src = left = min(remaining)
                _,benefit,dst = right = max(remaining-{left},key=lambda a:(a[1],a[2]))
                if benefit<=cost:
                    break
                dense[src],dense[dst] = 3,5
                remaining -= {left,right}
        for _,i,e in sorted(ranking)[:40*quota-sum(map(len,selected))]:
            selected[i].append(e)
    assert sum(map(len,selected))==40*quota
    assert sum(r['variants'][f'dense{b}']['bytes']-r['variants']['dense4']['bytes']
               for r,b in zip(rows,dense))==0
    return dict(dense=dense,selected=selected)
