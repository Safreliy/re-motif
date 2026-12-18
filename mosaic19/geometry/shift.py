"""Descriptive correlations by layer, with leave-one-layer sensitivity."""
import csv
import json
import statistics
import sys
from pathlib import Path
from .depth import rows


def effects(root):
    path = root/'teacher_all.json'
    stats = list(rows(path))
    teacher = {(r['layer'],r['split']):r['sha256'] for r in json.loads(path.read_text())}
    for row in stats:
        layer = row['layer']
        bank = json.loads((root/f'bank_L{layer:02d}_K176_S2_R0_all_q4x131.json').read_text())
        for split in ('train','calibration','dev'):
            assert teacher[layer,split]==bank['inputs'][split]['sha256']
        for phase in ('initial','trained'):
            row[phase] = bank[phase]['moe_nmse']
        row['delta'] = row['trained']-row['initial']
    for x in ('layer','dev_on_lt8','dev_unseen','js_bits'):
        for y in ('initial','trained','delta'):
            def corr(data):
                return statistics.correlation([r[x] for r in data],[r[y] for r in data])
            values = [corr(stats[:i]+stats[i+1:]) for i in range(len(stats))]
            yield dict(x=x,y=y,r=corr(stats),omit_one_min=min(values),omit_one_max=max(values))


if __name__=='__main__':
    data = list(effects(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
