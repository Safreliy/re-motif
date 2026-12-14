"""Illustrate the official CIFAR duplicate and recompute primary sensitivity from hard decisions."""
from base64 import b64decode
from hashlib import sha256
from statistics import mean
import numpy as np
from data import load,raw,ids_for,idhash
from report_atlas import png_url,FINE
from report_base import KEYS,number,table


def overlap(root):
    train,fine,coarse=raw(root,"cifar",False)
    query,y,ids=load(root,"cifar",17,"test")
    idx=int(np.flatnonzero(ids==1357).item())
    np.testing.assert_array_equal(train[32205],query[idx])
    if (int(coarse[32205]),int(fine[32205]))!=(17,52):
        raise ValueError("Wrong source record")
    _,label,_=raw(root,"cifar",True)
    if int(label[1357])!=96:raise ValueError("Wrong query record")
    supports={rep:ids_for(root,"cifar",17,"train",20,rep) for rep in range(5)}
    if [rep for rep,positions in supports.items() if 32205 in positions]!=[1]:
        raise ValueError("Unexpected duplicate intersection")
    return query[idx],int(y[idx]),idx,ids,supports


def overlap_section(root,rows):
    picture,label,idx,ids,supports=overlap(root)
    scores={k:[[],[],[]] for k in KEYS}
    for row in rows:
        rawscore=row["correct"]/row["n"]
        values=[rawscore]*3
        if row["task"]==17:
            if (idhash(ids)!=row["query"]["ids_hash"] or
                idhash(supports[row["rep"]])!=row["support"]["ids_hash"]):
                raise ValueError("Inconsistent CIFAR task 17 records")
            pred=b64decode(row["pred_b64"],validate=True)
            if sha256(pred).hexdigest()!=row["pred_hash"] or len(pred)!=len(ids):
                raise ValueError("Invalid prediction sequence")
            values[2]=(row["correct"]-int(pred[idx]==label))/(row["n"]-1)
            if row["rep"]==1:values[1]=values[2]
        for group,value in zip(scores[row["method"]],values):
            group.append(100*value)
    variants=[]
    for i,description in enumerate(("Все запросы","Без совпадения с поддержкой","Без совпадения с полным train")):
        values=[mean(scores[k][i]) for k in KEYS]
        variants.append([description,*[number(v,4) for v in values],number(values[-1]-values[0],4)])
    tbl=table(["Запросы","1, %","2, %","3, %","4, %","4 − 1, п.п."],variants)
    return f'''<details><summary>Один и тот же снимок под двумя метками</summary>
    <div class="paper"><div class="sample"><figure><img alt="Совпавшие пиксели CIFAR-100" src="{png_url(picture)}"></figure>
    <div><h3>Категория 17 · деревья</h3>
    <p>В train №32205 — {FINE[52]} (52), в test №1357 — {FINE[96]} (96). Эти пиксели совпадают до преобразования. При 20 метках на класс фото попало в поддержку только в повторе 1 из пяти с номерами 0–4.</p></div></div>
    <p>Среди 2 000 основных запросов это единственный точный повтор из train. В обучении библиотеки его нет. Основной результат сохраняет все запросы. При пересчёте сначала исключён запрос только для повтора с пересечением, затем для всех повторов. Задачи сохраняют равный вес.</p>
    {tbl}
    <p class="caption">По всему CIFAR-100 совпало 10 из 10 000 запросов, в шести парах различаются метки. У MNIST и Fashion-MNIST точных совпадений тестовых изображений с train обоих IDX-наборов не найдено. Проверка по SHA-256 пикселей не выявляет визуально близкие изображения с разными байтами.</p>
    </div></details>'''
