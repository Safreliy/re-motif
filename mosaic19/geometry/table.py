"""Join paired geometry and projection summaries, verifying weighted denominators."""
import csv
import json
import math
import sys
from pathlib import Path
from .reduce import report


def rows(directory):
    for path in sorted(directory.glob("projection_L??.json")):
        tag = path.stem.split("_")[-1]
        src = directory/f"geometry_{tag}.json"
        geom = json.loads(src.read_text())
        stats = report(src.with_suffix(".csv"))['functional']
        for k,row in json.loads(path.read_text()).items():
            def close(a,b):
                if not math.isclose(a,b,abs_tol=1e-5):
                    raise ValueError((path,k,a,b))
            close(1-row['coverage'],row['prune']**2)
            for name in ("S1","S2","S4","dense"):
                if name!="dense":
                    close(row[name],geom['maps'][f"{tag}_K{int(k):03d}_{name}"][1])
                close(row[name]**2,sum(row[t]['fraction']*(row[t][name] or 0)**2
                                        for t in ('rare','frequent')))
            yield dict(layer=tag,cal_tokens=geom['tokens'][0],dev_tokens=geom['tokens'][1],
                       K=k,n_pairs=stats['n'],raw_deg=stats['raw_deg'],aligned_deg=stats['aligned_deg'],
                       disjoint_pass75=stats['disjoint']['0.75'][1],
                       disjoint_pass90=stats['disjoint']['0.9'][1],
                       coverage=row['coverage'],coverage_by_energy=row['coverage_by_energy'],
                       omitted_seen=row['n_omitted_seen'],prune=row['prune'],S1=row['S1'],
                       S2=row['S2'],S4=row['S4'],dense=row['dense'],
                       omitted_S4=row['all']['S4'],omitted_dense=row['all']['dense'],
                       rare_S4=row['rare']['S4'],frequent_S4=row['frequent']['S4'])


if __name__=='__main__':
    data = list(rows(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
