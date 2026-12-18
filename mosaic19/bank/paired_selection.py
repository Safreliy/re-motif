"""Resample four documents jointly across layers. Endpoints from inverse empirical CDF."""
import itertools
import json
import sys
from pathlib import Path
from statistics import geometric_mean


def selection_ci(root,selection):
    records={}
    for k,rows in selection['layers'].items():
        records[k]=[]
        for row in rows:
            log=json.loads((root/('bank_'+row['name']+'.json')).read_text(encoding='utf8'))
            assert log['sha256']==row['sha256']
            labels=log['inputs']['dev']['docs']
            assert labels==['300000','300001','300002','300003']
            records[k].append(log['trained']['docs'])

    def delta(ids):
        scores=[]
        for k in ('176','192'):
            rates=[]
            for layer in records[k]:
                rates.append(sum(layer[i][2] for i in ids)/sum(layer[i][3] for i in ids))
            scores.append(geometric_mean(rates))
        return scores[0]-scores[1]

    draws=sorted(delta(sample) for sample in itertools.product('0123',repeat=4))
    return dict(delta=delta('0123'),lo=draws[6],hi=draws[249],
                negative=sum(x<0 for x in draws),draws=len(draws),
                leave_one_out=[delta('0123'.replace(i,'')) for i in '0123'])


if __name__=='__main__':
    result=selection_ci(Path(sys.argv[1]),json.loads(Path(__file__).with_name('selection.json').read_text()))
    print(json.dumps(result,indent=2))
