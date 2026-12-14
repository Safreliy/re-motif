"""Recompute the later validation-only pair experiment without PyTorch."""
import json
import random
from collections import Counter, defaultdict
from statistics import fmean

import numpy as np

from . import tasks
from .report_data import D, checkpoint, require
from .report_pilot import table, fmt


def check():
    rows=list(map(json.loads,(D/'raw/macro/macro.jsonl').read_text().splitlines()))
    base=list(map(json.loads,(D/'raw/axialA/metrics.jsonl').read_text().splitlines()))
    require(rows[:32]==base and len(rows)==96,'Macro baseline')
    data={f:tasks.data('val',16,0,32,f) for f in ('local','remote')}
    cells=defaultdict(dict)
    starts={}
    errors=[]
    for row in rows:
        s,i,m,f=(row[k] for k in ('bank_seed','task','method','family'))
        pid=row['program_id']
        require(row['phase']=='val' and row['updates']==200 and row['queries']==512,'Macro setup')
        require(s in (0,1) and m in ('transfer','frequent','random'),'Macro type')
        require(row['split_hash']==tasks.split_hash('val',16,f),'Split mismatch')
        require((s,pid) not in cells[m,f],'Duplicate')
        cells[m,f][s,pid]=row['nmse']
        source=checkpoint(row['source'])
        trained=checkpoint(row['checkpoint'])
        require(source['bank']==trained['bank'] and trained['programs'][i]==pid,'Frozen weights')
        ids=trained['indices'][i]
        if m!='transfer':
            require(row['map_bits']==128 and row['bank_bits']==2176,'Macro price')
            require(starts.setdefault((s,pid),trained['initial_indices'][i])==trained['initial_indices'][i],
                    'Initial map')
            if m=='frequent':
                counts=Counter(16*r[j]+r[j+1] for r in source['indices'] for j in range(59) if j%15!=14)
                chosen=sorted(range(256),key=lambda k:(-counts[k],k))[:16]
            else:
                chosen=random.Random(81000+s).sample(range(256),16)
            pairs=[list(divmod(k,16)) for k in chosen]
            require(pairs==trained['pairs'],'Pair selection')
            ids=[a for j,k in enumerate(ids) for a in ([k] if j%8==7 else pairs[k])]
            require(ids==trained['expanded'][i],'Expanded map')
        j=tasks.program_ids('val',f).index(pid)
        w=np.asarray(source['bank'][0])[ids].reshape(4,15,2,2)
        for z,y,field in [(0,1,'train_nmse'),(2,3,'nmse')]:
            x=data[f][z][j].astype(float)
            target=data[f][y][j].astype(float)
            for weights in w:
                a=np.zeros_like(x)
                for r in range(2):
                    for c in range(2):
                        a[:,r:r+15]+=x[:,c:c+15]*weights[None,:,r,c]
                a[:,1:-1]/=np.sqrt(2.)
                x=np.tanh(a)
            errors.append(abs(((x-target)**2).sum()/(target**2).sum()-row[field]))
    require(len(cells)==6 and all(len(v)==16 for v in cells.values()),'Incomplete macro trial')
    require(max(errors)<1e-5,'Macro scalar replay')
    return {k:fmean(v.values()) for k,v in cells.items()},max(errors)


def macros():
    values,err=check()
    print(f'Macro validation, max |ΔNMSE| {err:.3g}')
    rows=[]
    for m,label in [('transfer','Одиночные B16'),('frequent','Частые пары'),('random','Случайные пары')]:
        b,p=(2048,240) if m=='transfer' else (2176,128)
        rows.append([label,fmt(values[m,'local']),fmt(values[m,'remote']),b,p,b+p,b+16*p])
    return f'''<aside class="inset"><div class="tag pilot">Отдельная разведка · только validation</div>
<h3>Можно ли запоминать соседние плитки парами?</h3>
<p>После основного теста мы вернулись к двум банкам B16 из пилота. На исходных картах обучения посчитали частоты упорядоченных соседних пар внутри каждого слоя. Выбрали 16 самых частых сочетаний. В контроле взяли 16 случайных пар. Веса и сочетания заморожены, меняются только адреса на новых программах validation.</p>
{table('Словарь|Локальные|Дальние|Банк, бит|Карта, бит|1 задача, бит|16 задач, бит',rows)}
<p>Слой кодируют семь непересекающихся пар и одна одиночная плитка. Каждую пару определяют два четырёхбитных индекса. Общие 128 бит описания пар окупаются со второй задачи. В таблице полезная нагрузка без заголовка. На локальных задачах частые пары немного лучше случайных, на дальних хуже даже нулевого прогноза. Обе схемы уступили исходному B16 на обеих семьях. Серия не участвовала в отборе и не проверялась на test.</p></aside>'''


if __name__=='__main__':
    print(check())
