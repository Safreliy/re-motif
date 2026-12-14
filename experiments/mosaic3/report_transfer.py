"""Exploratory transfer of the very same CIFAR source library to new widths or domains."""
from collections import defaultdict
from hashlib import sha256
from statistics import mean
from report_base import KEYS,LABEL,number,signed,table
from report_results import paired,ci


def direct_section(root,direct,wide,domains):
    if not direct:return ""
    ref={}
    def key(r):
        c=r["config"]
        return r["dataset"],c["W"],c["L"],r["task"],r["method"],r["seed"],r["rep"]
    for r in [*wide,*domains]:
        if r["shot"]==(20 if r["dataset"]=="cifar" else 50):
            ref[key(r)]=r
    sections=defaultdict(lambda:defaultdict(dict))
    verified=set()
    for r in direct:
        cfg=r["config"]
        base=cfg["source"]
        if base not in verified:
            path="libraries/"+base+".json"
            if sha256((root/"main"/path).read_bytes()).digest()!=sha256((root/"direct"/path).read_bytes()).digest():
                raise ValueError("Direct source changed "+base)
            verified.add(base)
        mode=cfg["family"].split("_")[1]
        k=key(r)
        if k in sections[k[:3]][mode]:raise ValueError("Duplicate direct measurement")
        sections[k[:3]][mode][k]=r
    def delta(curr,base):
        def fn(v):
            other=base[key(v)]
            for field in ("support","query"):
                if v[field]["ids_hash"]!=other[field]["ids_hash"]:
                    raise ValueError("Direct comparison uses different images")
            return 100*(v["acc"]-other["acc"])
        return paired(curr,fn)
    more=[]
    body=[]
    for (domain,w,l),runs in sorted(sections.items()):
        title={"cifar":"CIFAR","mnist":"MNIST","fashion":"Fashion"}[domain]+f" · {w}×{l}"
        own=runs["own"]
        same=runs["shared"]
        values=[]
        for m in KEYS:
            subset=[r for r in own.values() if r["method"]==m]
            shared=[same[key(r)] for r in subset] if m!="hl" else subset
            if len(subset)!=(60 if domain=="cifar" else 15):
                raise ValueError("Incomplete direct queue")
            a=100*mean(r["acc"] for r in subset)
            b=100*mean(r["acc"] for r in shared)
            values.append(number(b))
            v=delta(subset,ref)
            u=delta(shared,own)
            more.append([title,LABEL[m],number(a),number(b),signed(v["mean"]),ci(v),
                         signed(u["mean"]) if m!="hl" else "—",ci(u) if m!="hl" else "—"])
        body.append([title,*values,signed(v["mean"]),ci(v)])
    grid=table(["Новая карта · W×L","1","2","3","4","4 − ориентир","95% ДИ"],body)
    details=table(["Карта","Метод","Свой","Общий","Свой − ориентир","95% ДИ","Общий − свой","95% ДИ"],more)
    return f'''<section id="direct"><div class="eyebrow">Дополнительная проверка · один и тот же словарь</div>
    <h2>Что меняется при переносе в другую сеть</h2>
    <p>Исходные файлы банка и определений скопированы из основной серии W64 L8. Совпали SHA-256 всех {len(verified)} использованных файлов. Для каждого seed во всех четырёх столбцах ниже одна библиотека варианта 4. Плоские карты берут из неё только строки.</p>
    <div class="paper">{grid}</div>
    <p>Для широкой сети ориентир — обучение отдельной исходной библиотеки той же ширины и глубины. Для MNIST ориентир — перенос с Fashion, для Fashion — с MNIST. В таблице точность в процентах и парная разность для варианта 4 в п.п. Использованы пять банков × три поддержки. В CIFAR 20 меток на класс, в IDX по 50.</p>
    <details><summary>Свой банк из CIFAR и общий банк варианта 4</summary>
    <p>«Свой» использует библиотеку W64 L8 соответствующего варианта, «Общий» — библиотеку варианта 4. Для №4 эти режимы совпадают.</p>
    <div class="paper">{details}</div></details>
    <p class="caption">Дополнение запланировано после заморозки, когда уже были видны отдельные результаты основного запуска. Повторно использованы те же запросы. Интервалы описательные. Для каждого IDX-набора разброс по разным задачам оценить нельзя.</p></section>'''


def direct_profiles(folder,direct):
    """Compare one dictionary in its original and transferred contexts."""
    from export_replay import read
    from export_shapley import attribution
    from export_stability import compare
    from math import isclose
    main=[r for r in read(folder/"records.json") if r["seed"]==200 and r["rep"]==0]
    new=read(folder/"direct.json")
    expected={r["id"]:r for r in direct if r["method"]=="hl" and r["seed"]==200 and r["rep"]==0}
    if len(new)!=18 or set(expected)!={r["id"] for r in new}:
        raise ValueError("Missing direct maps")
    if len(main)!=4 or len({r["library"] for r in main+new})!=1:
        raise ValueError("Expected one library with four reference tasks")
    peak=max(abs(x) for r in main+new for x in r["shapley"])
    def cell(value):
        color="0,121,107" if value>=0 else "181,65,36"
        alpha=.32*abs(value)/(peak or 1)
        return f'<span style="display:block;padding:4px;background:rgba({color},{alpha:.3f})">{signed(value)}</span>'
    rows=[]
    for r in sorted(main+new,key=lambda d:(d["dataset"],d["task"],d["W"],d["L"])):
        ds=r["dataset"]
        name=f'CIFAR · {r["task"]}' if ds=="cifar" else {"mnist":"MNIST","fashion":"Fashion"}[ds]
        tag=f'{name} · {r["W"]}×{r["L"]}'
        vals=attribution([100*n/r["n"] for n in r["correct"]])
        if len(vals)!=8 or any(not isclose(a,b,abs_tol=1e-9) for a,b in zip(vals,r["shapley"])):
            raise ValueError("Shapley summary mismatch")
        rho="—"
        if r["id"] in expected:
            if r["pred"]!=expected[r["id"]]["pred_hash"]:raise ValueError("Wrong reference")
            ref=[q["shapley"] for q in main if ds!="cifar" or q["task"]==r["task"]]
            corr,_=compare(vals,list(map(mean,zip(*ref))))
            if not isclose(corr,r["correlation"],abs_tol=1e-9):raise ValueError("Incorrect direct correlation")
            rho=number(corr,3)
        rows.append([tag,*map(cell,vals),rho])
    grid=table(["Карта",*[f"#{i}" for i in range(8)],"r"],rows)
    hashes=sum(r["full_pred_hash"]==r["pred"] for r in new)
    return f'''<details><summary>Те же восемь типов L2 при смене ширины, глубины и домена</summary>
    <p>Одна библиотека варианта 4, seed 200, первая поддержка. В ячейках вклад Шепли в точность, п.п. Бирюзовый означает прибавку, красный — потерю. Насыщенность имеет общий масштаб по всей таблице.</p>
    <div class="paper">{grid}</div>
    <p>Для каждой категории CIFAR коэффициент Пирсона r сопоставляет восемь вкладов с исходной картой 64×8 той же категории. Для MNIST и Fashion берём средний профиль четырёх исходных целевых карт CIFAR. В каждой строке пересчитаны все 256 подмножеств без повторного обучения. При полном включении типов совпало {hashes} из {len(new)} хешей предсказаний новых карт. Это проверка отдельного банка, перенос на другие банки по ней оценить нельзя.</p></details>'''
