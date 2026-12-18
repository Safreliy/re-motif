"""Tabulate audited measurements from the L00 three-seed pilot."""
import csv
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from statistics import mean, median

if __name__=='__main__':
    data = list(csv.DictReader(Path(__file__).with_name('l00.csv').read_text().splitlines()))
    fields = ('mode','rank','trainable','x40','bytes')
    key = itemgetter(*fields)
    print('| Метод | Ранг | Обучаемые | ×40 | Байт | Эксперт | MoE | с | allocated | reserved |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,g in groupby(sorted(data,key=key),key):
        rows = list(g)
        assert {r['seed'] for r in rows}=={'1901','1902','1903'} and len(rows)==3
        values = list(k)
        for field in ('expert_l2','moe_l2','fit_s','allocated','reserved'):
            v = [float(r[field]) for r in rows]
            values.append(str(int(max(v))) if field in ('allocated','reserved') else
                          f'{median(v):.4f}' if field=='fit_s' else f'{mean(v):.6f}')
        print('| '+' | '.join(values)+' |')
