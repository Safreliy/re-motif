"""Describe classes and prediction flips, retaining all matched K100 outcomes."""
from collections import defaultdict
from hashlib import sha256
import json
from zipfile import ZipFile
from pathlib import Path
import argparse

import numpy as np
from report_parts import number as fmt, table

METHODS=["frequency","static","local_frequency","local_static"]


def collect(archives,runs,methods=METHODS):
    tasks=defaultdict(lambda:defaultdict(dict))
    for file in archives:
        with ZipFile(file) as z:
            for row in json.loads(z.read("index.json")):
                m=row["meta"]
                if m["method"] not in methods:
                    continue
                path=(runs/file.stem/row["raw"]).with_suffix(".npz")
                assert sha256(path.read_bytes()).hexdigest()==m["npz_sha"]
                with np.load(path) as data:
                    pred,ref,ids=(data[k] for k in ("pred","y","example_id"))
                    np.testing.assert_array_equal(pred,data["logits"].argmax(1))
                case=tasks[m["task"]][m["bank"],m["support"]]
                assert m["method"] not in case and int((pred==ref).sum())==m["correct"]
                if case:
                    np.testing.assert_array_equal(ref,case["y"])
                    np.testing.assert_array_equal(ids,case["ids"])
                case.update(y=ref,ids=ids)
                case[m["method"]]=pred
    result={}
    for task,cells in sorted(tasks.items()):
        n=1+int(next(iter(cells.values()))["y"].max())
        matrices=np.zeros((len(methods),n,n),dtype=np.int64)
        gained,lost,flipped=np.zeros((3,n),dtype=np.int64)
        for row in cells.values():
            y=row["y"]
            for j,k in enumerate(methods):
                np.add.at(matrices[j],(y,row[k]),1)
            g,b=(row[k] for k in methods[:2])
            np.add.at(gained,y,(g==y)&(b!=y))
            np.add.at(lost,y,(b==y)&(g!=y))
            np.add.at(flipped,y,b!=g)
        assert np.array_equal(gained-lost,matrices[0].diagonal()-matrices[1].diagonal())
        result[task]=dict(cells=len(cells),gained=gained.tolist(),lost=lost.tolist(),flipped=flipped.tolist(),
                          confusion={k:matrices[j].tolist() for j,k in enumerate(methods)})
    return result


def check(data,stats):
    """Compare the direct count from NPZ with the independent analysis of the 540 matrix jobs."""
    keys=dict(zip(METHODS,["spatial_growth","spatial_static","local_growth","local_static"]))
    for domain in ("c100","c10"):
        rows={t:v for t,v in data.items() if (t=="c10all")==(domain=="c10")}
        for method,key in keys.items():
            s=stats[domain]["methods"][key]
            assert s["classes_pct"].keys()==rows.keys()
            assert s["cells"]==sum(row["cells"] for row in rows.values())
            correct=total=0
            for t,row in rows.items():
                matrix=np.array(row["confusion"][method])
                correct+=matrix.trace()
                total+=matrix.sum()
                np.testing.assert_allclose(matrix.diagonal()*100/matrix.sum(axis=1),
                                           s["classes_pct"][t],rtol=0,atol=1e-9)
            assert s["correct"]==correct and s["n"]==total
        effect=stats[domain]["effects"]["growth_spatial"]
        for metric,key in zip(("flipped","gained","lost"),("changed","wins","losses")):
            assert effect[key]==sum(sum(row[metric]) for row in rows.values())


def render(data,trace,methods=METHODS):
    assert data.keys()==trace["tasks"].keys()
    cards=[]
    totals=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    for task,actual in trace["tasks"].items():
        row=data[task]
        labels=actual["labels"]
        counts=[]
        for j,label in enumerate(labels):
            values=[row["confusion"][k][j] for k in methods]
            n=sum(values[0])
            assert all(sum(r)==n for r in values)
            pct=[100*v[j]/n for v in values]
            wrong=max((k for k in range(len(labels)) if k!=j),key=lambda k:values[0][k])
            hit=values[0][wrong]
            counts.append([label,*[fmt(x,2) for x in pct],fmt(pct[0]-pct[1],2,True),
                           fmt(row["gained"][j],0),fmt(row["lost"][j],0),
                           labels[wrong]+" · "+fmt(hit,0) if hit else "—"])
        total=sum(map(sum,row["confusion"][methods[0]]))
        flips=sum(row["flipped"])
        gained,lost=(sum(row[k]) for k in ("gained","lost"))
        totals["CIFAR-10" if task=="c10all" else "CIFAR-100"]+=[total,flips,gained,lost]
        detail=f"Из {fmt(total,0)} ответов разошлись {fmt(flips,0)}. Рост исправил {fmt(gained,0)} ошибок базы, добавил {fmt(lost,0)} новых и в {fmt(flips-gained-lost,0)} случаях заменил один неверный класс другим."
        examples=[]
        for ix,sample in enumerate(actual["examples"]):
            pred=[actual["maps"][m]["gpu"][ix] for m in methods]
            truth=sample["truth"]
            caption=f'№ {sample["id"]} · {labels[truth]}'
            info=f'Рост — {labels[pred[0]]}, база — {labels[pred[1]]}'
            examples.append(f'<button class="exampleJump" data-example="{ix}" data-task="{task}"><b>{caption}</b><span>{info}</span></button>')
        cards.append(f'''<details class="failure"><summary>{actual["title"]} · {task}</summary>
        <p>{detail}</p>
        {table(["Истина","Рост, %","База, %","Лок. рост, %","Лок. база, %","Δ роста, п.п.","Исправлено","Добавлено","Частая ошибка роста"],counts)}
        <div class="exampleList">{"".join(examples)}</div></details>''')
    breakdown=[]
    for d,(n,f,g,l) in totals.items():
        assert 0<=g+l<=f<=n
        breakdown.append([d,fmt(n,0),fmt(f,0),fmt(100*f/n,2),fmt(g,0),fmt(l,0),fmt(f-g-l,0),fmt(g-l,0,True)])
    return f'''<section class="section" id="errors">
    <p class="eyebrow">Ошибки · описательный срез</p>
    <h2>Что изменилось для каждого класса</h2>
    <p class="lead">Сравнение пространственных моделей с ростом и базой на одних и тех же кадрах. В таблицах собраны все сочетания банка и поддержки, поэтому одно изображение встречается многократно. Разность исправленных и добавленных ошибок даёт итоговое изменение числа верных ответов.</p>
    {table(["Набор","Ответы","Разошлись","Доля, %","Исправлено","Добавлено","Две разные ошибки","Δ верных"],breakdown)}
    <p>В таблицах по классам последний столбец показывает самый частый ошибочный прогноз и число таких ошибок.</p>
    <p>Откройте категорию и выберите пример, чтобы перейти к его пути через модель. Для иллюстрации показан банк 0 на поддержке 0. Эти разборы не использовались в выборе модели.</p>
    {"".join(cards)}</section>'''


CSS="""
.failure{border-bottom:1px solid var(--line);padding:.8rem 0}
.failure summary{color:var(--green);font-weight:620;font-size:1rem}
.exampleList{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.6rem;margin-top:1rem}
.exampleJump{background:#e8efea;padding:.9rem;border-radius:9px;text-align:left;border:1px solid #c4dacf}
.exampleJump b,.exampleJump span{display:block}
.exampleJump span{margin-top:.4rem}
.exampleJump:after{content:'Открыть путь ↗';display:block;color:var(--green);font-weight:600;margin-top:.8rem}
@media(max-width:800px){.exampleList{grid-template-columns:repeat(2,minmax(0,1fr))}}
"""


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("archives",type=Path,nargs="+")
    p.add_argument("--methods",nargs="+",default=METHODS)
    args=p.parse_args()
    args.output.write_text(json.dumps(collect(args.archives,args.runs,args.methods),indent=2)+"\n")
