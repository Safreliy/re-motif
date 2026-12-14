"""Render paired effects, sensitivity, classes and map diagnostics from raw job records."""
from collections import defaultdict
from statistics import mean
from math import ceil
import numpy as np
from stats import compare, interval
from bits import count
from report_atlas import COARSE, LABELS
from report_base import KEYS, LABEL, number, percent, signed, table

EFFECTS={"hl-ff":"4 − 1","hl-fl":"4 − 2","hl-hf":"4 − 3","interaction":"4 − 3 − 2 + 1"}
COLORS=["#566983","#005f92","#ae4b37","#037565"]


def ci(d, adjusted=False):
    k="_adj" if adjusted else ""
    if d["lo"+k] is None:
        return "—"
    return "["+number(d["lo"+k])+"; "+number(d["hi"+k])+"]"


def cell_config(r):
    c=r["config"]
    m=r["method"]
    return dict(c, hier=m in ("hf","hl"), route="learned" if m in ("fl","hl") else "fixed")


def matrix(report,rows):
    stats=report["accuracy"]
    costs={r["method"]:count(cell_config(r),16)["total"]/16 for r in rows if r["method"] in KEYS}
    cells=[]
    for name,k in zip(["Фиксированные связи","Обучаемые связи"],KEYS[:2]):
        cells.append(f'<b class="column">{name}</b>')
    for j,(name,keys) in enumerate(zip(["Плоская","L2"],[KEYS[:2],KEYS[2:]])):
        cells.append(f'<b class="row">{name}</b>')
        for k in keys:
            i=KEYS.index(k)
            cells.append(f'''<div class="matrixCell" style="border-color:{COLORS[i]}">
            <small>№ {i+1}</small><strong>{number(stats[k]["mean"])} %</strong>
            <small>{number(costs[k],0)} бит</small></div>''')
    return '<div class="matrix"><div></div>'+"".join(cells)+'</div>'


def forest(report):
    groups=report["contrasts"]
    bound=max(1,ceil(max(abs(d[k]) for d in groups.values() for k in ("lo_adj","hi_adj"))))
    X=lambda v:240+v*145/bound
    s=['<svg class="forest" viewBox="0 0 458 228" role="img" aria-label="Парные эффекты в процентных пунктах">']
    for v in [-bound,0,bound]:
        s.append(f'<path d="M{X(v)} 14v177" stroke="#adb9c6" stroke-dasharray="3 3"/>')
        s.append(f'<text x="{X(v)}" y="213" text-anchor="middle">{v}</text>')
    for j,(key,label) in enumerate(EFFECTS.items()):
        d=groups[key]
        y=j*45+32
        s.append(f'<text x="0" y="{y+5}" font-size="13">{label}</text>')
        for ext,width,color in [("_adj",2,"#566983"),("",7,"#007e70")]:
            a,b=X(d["lo"+ext]),X(d["hi"+ext])
            s.append(f'<path d="M{a} {y}H{b}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')
        s.append(f'<circle cx="{X(d["mean"])}" cy="{y}" r="5" fill="#14233d" stroke="white"/>')
        s.append(f'<text x="457" y="{y+5}" text-anchor="end" font-weight="600">{signed(d["mean"])}</text>')
    return "".join(s)+"</svg>"


def margins(report):
    tabs=[]
    for key,name in [("task","Категория"),("seed","Seed банка"),("rep","Поддержка")]:
        body=[]
        for i,value in enumerate(report["levels"][key]):
            title=str(value)+(f" · {COARSE[value]}" if key=="task" and value>=0 else "")
            cells=[number(report["accuracy"][m]["margins"][key][i]) for m in KEYS]
            delta=[signed(report["contrasts"][c]["margins"][key][i]) for c in EFFECTS]
            body.append([title,*cells,*delta])
        tabs.append(table([name,"1, %","2, %","3, %","4, %",*EFFECTS.values()],body))
    return '<div class="paper">'+'</div><div class="paper">'.join(tabs)+'</div>'


def by_class(rows,ids):
    groups=defaultdict(list)
    for r in rows:
        if r["method"] in KEYS:
            groups[r["task"],r["method"]].append(r)
    dataset=rows[0]["dataset"]
    panels=[]
    for task,classes in sorted(ids.items()):
        title=COARSE[task] if dataset=="cifar" else dataset
        body=[]
        cms=[sum(np.asarray(x["cm"],dtype=int) for x in groups[task,k]) for k in KEYS]
        for j,label_id in enumerate(classes):
            label=LABELS[dataset][label_id]
            scores=[100*cm[j,j]/cm[j].sum() for cm in cms]
            wrong=cms[-1][j].copy()
            wrong[j]=0
            confusion=LABELS[dataset][classes[wrong.argmax()]] if wrong.any() else "—"
            body.append([f"{label_id} · {label}",*(number(v) for v in scores),signed(scores[-1]-scores[0]),confusion])
        panels.append(f'<h3>{title}</h3>'+table(["ID · класс","1, %","2, %","3, %","4, %","4 − 1","Частая ошибка №4"],body))
    return '<div class="paper">'+'</div><div class="paper">'.join(panels)+'</div>'


def primary(rows,ids):
    report=compare(rows)
    effects=report["contrasts"]
    d=effects["hl-ff"]
    configs={r["method"]:cell_config(r) for r in rows}
    saving=1-count(configs["hl"],16)["total"]/count(configs["ff"],16)["total"]
    accuracy=d["mean"]>=2 and d["lo_adj"]>0
    compact=saving>=.25 and d["lo_adj"]>=-1
    conclusion=("Оба критерия выполнены" if accuracy and compact else
                "Критерий качества выполнен" if accuracy else
                "Критерий сжатия выполнен" if compact else
                "На 30 % меньше бит. Выигрыш по точности не доказан" if .295<=saving<.305 else
                "Практические критерии не подтверждены")
    intervals=table(["Сравнение","Δ, п.п.","95% ДИ","ДИ с поправкой"],
                    [[label,signed(effects[key]["mean"]),ci(effects[key]),ci(effects[key],True)]
                     for key,label in EFFECTS.items()])
    secondary=table(["Дополнительный эффект","Δ, п.п.","95% ДИ"],
                    [[label,signed(report["descriptive"][k]["mean"]),ci(report["descriptive"][k])]
                      for k,label in [("topology","Топология в среднем"),("hierarchy","Иерархия в среднем"),
                                      ("fl-ff","Топология без L2 · 2 − 1"),("hf-ff","L2 на фиксированном графе · 3 − 1")]])
    t,s,r=(len(report["levels"][k]) for k in ("task","seed","rep"))
    return f'''<section id="primary"><div class="eyebrow">Основной опыт · CIFAR-100 · 20 меток на класс</div>
    <h2>{conclusion}</h2>
    <p>На каждой из четырёх новых задач вариант 4 с макросами и обучаемыми связями оказался точнее варианта 1 с плоским словарём и фиксированными связями. Средний выигрыш {signed(d["mean"])} п.п. Номинальный 95% интервал {ci(d)} п.п. После поправки на четыре проверки он расширяется до {ci(d,True)} п.п.</p>
    <p>При 16 картах хранение обходится на {percent(saving)} дешевле. Для подтверждения сжатия нижняя граница должна быть не ниже −1 п.п. Получено {number(d["lo_adj"])} п.п., поэтому не удаётся исключить потерю больше допустимой.</p>
    <div class="duo"><div class="paper"><h3>Точность и размер карты</h3>
    {matrix(report,rows)}
    <p class="caption">Доля правильных ответов при дискретном выборе адресов. Расход на задачу включает 1/16 общей библиотеки. Случайный ответ даёт в среднем 20 %.</p></div>
    <div class="paper"><h3>Разности в процентных пунктах</h3>
    {forest(report)}
    <p class="caption">Точка — среднее, толстая линия — 95% интервал, тонкая — интервал с поправкой Бонферрони. Последняя строка показывает взаимодействие факторов.</p></div></div>
    <p>На одном и том же фиксированном графе иерархия добавляет {signed(report["descriptive"]["hf-ff"]["mean"])} п.п. С иерархией переход к обучаемым связям даёт ещё {signed(effects["hl-hf"]["mean"])} п.п. Взаимодействие {signed(effects["interaction"]["mean"])} п.п. не свидетельствует о дополнительном выигрыше сочетания сверх суммы отдельных эффектов.</p>
    <div class="duo"><div class="paper">{intervals}</div><div class="paper">{secondary}</div></div>
    <p class="caption">Критерий качества требует от 4 − 1 хотя бы +2 п.п. и положительную скорректированную нижнюю границу. Для сжатия нужны экономия ≥25 % при 16 картах и нижняя граница ≥−1 п.п. Дополнительные эффекты описательные.</p>
    <details><summary>Как получены интервалы · {t} задачи × {s} банков × {r} выборок</summary>
    <p>Пары совпадают по категории, seed банка, набору размеченных примеров и запросам. Сначала считаем разность внутри каждой пары. Затем усредняем с равным весом. Для каждого из трёх факторов берём дисперсию его средних и делим на число уровней. Сумму под корнем умножаем на квантиль Стьюдента с {d["df"]} степенями свободы. Оценка приближённая и может быть консервативной из-за повторного учёта взаимодействий.</p>
    <p>Интервалы условны на наборе запросов. Повторные оценки одних изображений не считаются независимыми опытами. Четыре категории дают мало информации о других доменах. Для четырёх основных сравнений используется уровень ошибки 0,05/4 на каждое.</p></details>
    <details><summary>Разброс по задачам, банкам и выборкам</summary>{margins(report)}</details>
    <details><summary>Все классы и частые ошибки</summary>
    <p class="caption">Точность внутри истинного класса. Для №4 показана самая частая ошибочная метка по сумме матриц ошибок.</p>
    {by_class(rows,ids)}</details></section>'''


def paired(rows, fn, family=1):
    values={(r["task"],r["seed"],r["rep"]):fn(r) for r in rows}
    dims=[sorted({k[i] for k in values}) for i in range(3)]
    if len(values)!=len(rows):
        raise ValueError("Duplicate cell")
    return interval([[[values[a,b,c] for c in dims[2]] for b in dims[1]] for a in dims[0]],family=family)


def diagnostic_section(rows):
    g={k:[r for r in rows if r["method"]==k] for k in KEYS}
    wiring=[]
    checks=[]
    for k,data in g.items():
        q=[r["diagnostics"] for r in data]
        def metric(key):
            return mean(m[key] for m in q)
        live=min(m["live_inputs"] for m in q)
        fraction=min(r["diagnostics"]["live_placements"]/(r["config"]["L"]*r["config"]["W"]) for r in data)
        wiring.append([LABEL[k],percent(metric("route_changed")),percent(metric("bridge")),
                       number(metric("distance")),percent(metric("secondary_coverage")),live,percent(fraction)])
        for key,label in [("fixed_pp","Фиксированные связи"),("initial_pp","Стартовые связи"),
                          ("shuffle_pp","Перестановка внутри слоя"),("exchange_pp","Связи другой задачи"),
                          ("top_pp","Частый макрос"),("matched_pp","Столько же случайных мест")]:
            if key in data[0]["ablations"]:
                v=paired(data,lambda r:r["ablations"][key])
                checks.append([LABEL[k],label,signed(v["mean"]),ci(v)])
        if "top_pp" in data[0]["ablations"]:
            v=paired(data,lambda r:r["ablations"]["top_pp"]-r["ablations"]["matched_pp"])
            checks.append([LABEL[k],"<b>Частый минус случайные</b>",signed(v["mean"]),ci(v)])
    network=table(["Вариант","Изменено","Мосты","Расстояние","Охват вторым портом","Живые входы, мин.","Живые места, мин."],wiring)
    drops=table(["Вариант","Замена или отключение","Потеря, п.п.","95% ДИ"],checks)
    return f'''<section id="diagnostics"><div class="eyebrow">Проверки готового графа</div>
    <h2>Какие связи используются</h2>
    <div class="paper">{network}</div>
    <p class="caption">Изменения считаются от инициализации. Расстояние — длина кратчайшей дуги между входами на кольце ширины W. Охват — доля разных каналов на втором порту в среднем по слоям. Живые места принадлежат пути с ненулевыми весами от входа к голове.</p>
    <h3>Что произойдёт при замене</h3>
    <p>У уже адаптированной карты №4 замена маршрутов связями другой задачи снижает точность в среднем на {number(mean(r["ablations"]["exchange_pp"] for r in g["hl"]))} п.п. Это измеряет зависимость от согласованности маршрутов и адресов. Обученная с начала карта с фиксированными связями может подобрать другие адреса и голову.</p>
    <p>Положительная потеря означает, что точность упала. Маршруты меняются без переобучения при неизменных адресах блоков. Последний контроль удаляет столько же размещений в каждом слое, сколько занимает самый частый макрос.</p>
    <div class="paper">{drops}</div>
    <p class="caption">Интервалы описательные. Чувствительность к подмене уже согласованных частей показывает их совместную работу. Выигрыш обучения маршрутов оценивается сравнением отдельно обученных вариантов.</p></section>'''
