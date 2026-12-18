"""Calibration-only coverage and packed tensor bytes. No inferred quality or throughput."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys


def coverage(path):
    raw = path.read_bytes()
    data = json.loads(raw)
    assert len(data['energy'])==len(data['order'])==len(data['counts'])==40
    for n in (64,96,138):
        energies, routes, by_count, freq_routes = [],[],[],[]
        for e,c,order in zip(data['energy'],data['counts'],data['order']):
            assert len(e)==len(c)==256 and sum(c)==5376*8
            assert all(math.isfinite(v) and v>=0 for v in e)
            assert order==sorted(range(256),key=lambda i:-e[i])
            by_count.append(sum(e[i] for i in sorted(range(256),key=lambda i:-c[i])[:n])/sum(e))
            freq_routes.append(sum(sorted(c,reverse=True)[:n])/sum(c))
            energies.append(sum(e[i] for i in order[:n])/sum(e))
            routes.append(sum(c[i] for i in order[:n])/sum(c))
        extra = 40*(n*393216+256*2)
        experts = 40*213909504+extra
        yield dict(q3_per_layer=n,extra=extra,experts=experts,ratio=32220119040/experts,
                   expected_dense4_ple1=12936795672+256+extra,
                   mean_layer_energy=mean(energies),min_layer_energy=min(energies),
                   weakest_layer=energies.index(min(energies)),mean_layer_routes=mean(routes),
                   mean_energy_by_frequency=mean(by_count),mean_routes_by_frequency=mean(freq_routes),sha256=hashlib.sha256(raw).hexdigest())


if __name__=='__main__':
    rows = list(coverage(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
