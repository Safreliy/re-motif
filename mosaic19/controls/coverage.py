"""Macro-average energy and assignment shares under two ranking rules."""
import csv
import json
import statistics
import sys
from pathlib import Path


def table(source,k=138):
    rows = json.loads(Path(source).read_bytes())
    assert rows['depth']==len(rows['counts'])==len(rows['energy'])==40
    for name in ('energy','counts'):
        shares = []
        for i,rank in enumerate(rows[name]):
            weights,counts = rows['energy'][i],rows['counts'][i]
            assert sum(counts)==5376*8 and len(weights)==len(counts)==256
            ids = sorted(range(256),key=lambda j:(-rank[j],j))[:k]
            shares.append([sum(x[j] for j in ids)/sum(x) for x in (weights,counts)])
        yield [name,*map(statistics.mean,zip(*shares))]


if __name__=='__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['rank_by','energy_share','assignment_share'])
    out.writerows(table(sys.argv[1]))
