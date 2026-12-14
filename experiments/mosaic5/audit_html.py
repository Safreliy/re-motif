"""Inspect numbers actually printed in HTML, without importing the report generator."""
from html.parser import HTMLParser
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json
import sys
import numpy as np
from audit_splits import DOC, require


class Tables(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.tables=[]
        self.active=False
        self.feed(source)

    def handle_starttag(self,tag,attrs):
        if tag=='table':
            self.tables.append([])
        if tag=='tr':
            self.tables[-1].append([])
        if tag in ('th','td'):
            self.active=True
            self.tables[-1][-1].append('')

    def handle_data(self,data):
        if self.active:
            self.tables[-1][-1][-1]+=data

    def handle_endtag(self,tag):
        if tag in ('th','td'):
            self.active=False

    def rows(self, label, count):
        found=[t[1:] for t in self.tables if t and t[0][:len(label)]==label]
        require(len(found)==count, (label,count,len(found)))
        return found


METHODS=('spatial_growth','spatial_static','local_growth','local_static','fixed','randomize',
         'discrete','free','iv_grow','iv_static','linear_q4','cnn','cnn_aug')
EFFECTS=('growth_spatial','space_base','space_growing','growth_local','interaction')


def audit(root,path):
    raw=path.read_bytes()
    tables=Tables(raw.decode())
    stats=json.loads((DOC/'stats_main.json').read_bytes())
    counts=Counter()

    def check(section,s,x):
        n=''.join(s.split()).strip('%').replace('−','-').replace(',','.')
        digits=len(n.split('.')[1]) if '.' in n else 0
        require(abs(float(n)-x)<=.5000001*10**(-digits), (section,s,x))
        counts[section]+=1

    def interval(s,values):
        parts=s.strip('[]').split('…')
        require(len(parts)==2, s)
        for val,target in zip(parts,values):
            check('interval',val,target)

    main=tables.rows(['Связи','База, %'],2)
    effects=tables.rows(['Эффект','Разность'],2)
    costs=tables.rows(['Модель','Top-1'],2)
    pairs=tables.rows(['Набор','Ответы'],1)[0]
    for idx,d in enumerate(('c100','c10')):
        ref=stats[d]
        for i,row in enumerate(main[idx]):
            check('matrix',row[1],ref['methods'][METHODS[2*i+1]]['mean'])
            check('matrix',row[2],ref['methods'][METHODS[2*i]]['mean'])
            check('matrix',row[3],ref['effects'][EFFECTS[3*i]]['mean'])
        require(len(effects[idx])==len(EFFECTS),d)
        for row,e in zip(effects[idx],EFFECTS):
            target=ref['effects'][e]
            check('effect',row[1],target['mean'])
            interval(row[2],target['ci95'])
            interval(row[3],target['ci_adjusted'])
        require(len(costs[idx])==len(METHODS),d)
        for row,m in zip(costs[idx],METHODS):
            check('top1',row[1],ref['methods'][m]['mean'])
        eff=ref['effects']['growth_spatial']
        n,diff,w,l=[eff[k] for k in ('n','changed','wins','losses')]
        for s,x in zip(pairs[idx][1:],(n,diff,100*diff/n,w,l,diff-w-l,w-l)):
            check('pair',s,x)
    categories=tables.rows(['Категория','Связи + рост, %'],1)[0]
    require(len(categories)==8,'target categories')
    for row in categories:
        task=row[0][:3]
        for s,m in zip(row[1:5],METHODS):
            check('category',s,stats['c100']['methods'][m]['per_task'][task])
        for s,e in zip(row[5:],(*EFFECTS[:3],EFFECTS[-1])):
            check('category',s,stats['c100']['effects'][e]['per_task'][task])

    classes=tables.rows(['Истина','Рост, %','База, %'],9)
    for i,rows in enumerate(classes):
        task=f'c{i+12}' if i<8 else 'c10all'
        d='c100' if i<8 else 'c10'
        require(len(rows)==(5 if i<8 else 10),task)
        flips=np.zeros((len(rows),2),dtype=int)
        wrong=np.zeros((len(rows),len(rows)),dtype=int)
        for b in range(5):
            for r in range(3):
                base=root/f't100m{b}'
                suffix=f'_{task}_100_{b}_{r}.npz'
                with np.load(base/('frequency'+suffix)) as g,np.load(base/('static'+suffix)) as s:
                    y=g['y']
                    p=g['logits'].argmax(1)
                    q=s['logits'].argmax(1)
                    for j,mask in enumerate(((p==y)&(q!=y),(p!=y)&(q==y))):
                        flips[:,j]+=np.bincount(y[mask],minlength=len(rows))
                    np.add.at(wrong,(y[p!=y],p[p!=y]),1)
        for j,row in enumerate(rows):
            pct=[stats[d]['methods'][m]['classes_pct'][task][j] for m in METHODS[:4]]
            for s,x in zip(row[1:8],(*pct,pct[0]-pct[1],*flips[j])):
                check('class',s,x)
            check('class',row[8].split('·')[-1],wrong[j].max())
    if any(t[0][:2]==['Поддержка','Пар'] for t in tables.tables):
        extra=json.loads((DOC/'stats_extra.json').read_bytes())
        all_k=dict(extra,K100=stats)
        summary=tables.rows(['Поддержка','Пар'],2)
        control=tables.rows(['Метод','Ячеек','Top-1, %'],8)
        detailed=tables.rows(['Эффект','Δ, п.п.','ДИ 95%'],8)
        for idx,d in enumerate(('c100','c10')):
            require(len(summary[idx])==4,'support settings')
            for i,k in enumerate(('K20','K100','K500','full')):
                ref=all_k[k][d]
                row=summary[idx][i]
                a=ref['methods']
                e=ref['effects']
                for col,val in [(1,e['growth_spatial']['cells']),(2,a['spatial_static']['mean']),
                                (3,a['spatial_growth']['mean']),(4,e['growth_spatial']['mean']),
                                (6,e['space_base']['mean']),(7,e['space_growing']['mean'])]:
                    check('supports',row[col],val)
                interval(row[5],e['growth_spatial']['ci95'])
                methods=[m for m in METHODS if m in a]
                block=idx*4+i
                require(len(methods)==len(control[block]),'method coverage')
                for m,r in zip(methods,control[block]):
                    check('methods',r[1],a[m]['cells'])
                    check('methods',r[2],a[m]['mean'])
                    interval(r[3],a[m]['ci95'])
                require(len(detailed[block])==5,'factorial coverage')
                for term,r in zip(EFFECTS,detailed[block]):
                    check('effects_by_k',r[1],e[term]['mean'])
                    interval(r[2],e[term]['ci95'])
        estimates=json.loads((DOC/'stats_cnn.json').read_bytes())['results']
        comparisons=tables.rows(['Набор','Примеров','CNN+, %'],1)[0]
        conditions=[(d,k) for d in ('c100','c10') for k in ('K20','K100','K500','full') if d in estimates[k]]
        require(len(comparisons)==len(conditions),'CNN coverage')
        for (d,k),row in zip(conditions,comparisons):
            methods=all_k[k][d]['methods']
            check('CNN',row[2],methods['cnn_aug']['mean'])
            for i,m in enumerate(('spatial_static','spatial_growth')):
                effect=estimates[k][d][m]
                check('CNN',row[3+3*i],methods[m]['mean'])
                check('CNN',row[4+3*i],effect['mean'])
                interval(row[5+3*i],effect['ci95'])
    return dict(html_sha256=sha256(raw).hexdigest(),checked=counts,total=sum(counts.values()))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
