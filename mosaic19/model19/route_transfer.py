"""Cross-tabulate technical dev coverage, holding expert IDs and DP6 plans fixed."""
import csv
import json
from pathlib import Path
import sys


def transfer(root):
    def read(filename):
        return json.loads((root/filename).read_bytes())
    for i,p,f in [(0,'pilot','full'),(3,'first','full03'),(20,'middle','full20')]:
        bits = read('dp_plan.json')[str(i)]
        assert len(bits)==256
        def split(tag):
            return {r['split']:r for r in read(f'teacher_{tag}.json') if r['layer']==i}
        pilot, full = split(p), split(f)
        dp = read('dp_calibration.json')[str(i)]
        assert dp['bits']==bits and pilot['calibration']['sha256']==dp['calibration_sha256']
        def dropped(counts):
            return sum(v for v,b in zip(counts,bits,strict=True) if b==0)
        assert dropped(pilot['calibration']['counts'])==dp['dropped']
        check = read('dp_check.json')[str(i)]
        assert check['dev_sha256']==pilot['dev']['sha256']
        assert dropped(pilot['dev']['counts'])==check['dropped']
        dev = full['dev']['counts']
        for split_name in ('train','calibration'):
            for size,rows in [('pilot',pilot),('full',full)]:
                counts = rows[split_name]['counts']
                yield dict(layer=i,split=split_name,size=size,docs=rows[split_name]['docs'],
                           full_dev_routes=sum(dev),
                           unseen=sum(v for v,n in zip(dev,counts,strict=True) if n==0),
                           lt8=sum(v for v,n in zip(dev,counts,strict=True) if n<8),
                           fixed_dp6_dropped=dropped(dev),pilot_dp6_dropped=check['dropped'],
                           pilot_routes=sum(pilot['dev']['counts']))


if __name__=="__main__":
    rows = list(transfer(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
