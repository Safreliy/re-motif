"""Calibration support of routes on a fixed expanded dev set."""
import csv
import json
import sys
from pathlib import Path


def coverage(root,layer,early,full):
    def read(name,split):
        records = json.loads((root/(name+'.json')).read_text())
        row, = [d for d in records if d['layer']==layer and d['split']==split]
        assert len(row['counts'])==256 and sum(row['counts'])==8*row['tokens']
        return row
    dev = read(full,'dev')
    small,large = read(early,'calibration'),read(full,'calibration')
    path = root/f'extend_L{layer:02d}.json'
    if path.exists():
        inputs = json.loads(path.read_text())['inputs']
        assert [d['sha256'] for d in inputs]==[d['sha256'] for d in (small,large,dev)]
    for cal in (small,large):
        yield dict(layer=layer,cal_docs=cal['docs'],dev_docs=dev['docs'],
                   dev_routes=sum(dev['counts']),cal_lt8=sum(c<8 for c in cal['counts']),
                   dev_on_lt8=sum(d for c,d in zip(cal['counts'],dev['counts']) if c<8),
                   dev_unseen=sum(d for c,d in zip(cal['counts'],dev['counts']) if c==0),
                   cal_sha256=cal['sha256'],dev_sha256=dev['sha256'])


if __name__=='__main__':
    sources = [(0,'teacher_early','teacher_full'),(3,'teacher_first','teacher_full03'),
               (20,'teacher_middle','teacher_full20')]
    rows = [r for args in sources for r in coverage(Path(sys.argv[1]),*args)]
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
