"""Storage, support and accuracy shown jointly, with explicit denominators."""
from statistics import mean
from html import escape
import json
from bits import count
from export_quant import qcount
from report_base import KEYS,LABEL,number,percent,table,signed
from report_results import COLORS,cell_config,ci
from stats import compare


def accuracy(rows):
    return {m:100*mean(r["correct"]/r["n"] for r in rows if r["method"]==m) for m in KEYS}


def qaccuracy(rows):
    out={}
    for m in KEYS:
        group=[r for r in rows if r["method"]==m]
        if not all("q8_correct" in r["stats"] for r in group):
            return None
        out[m]=100*mean(r["stats"]["q8_correct"][r["config"]["tasks"].index(r["task"])]/r["n"]
                        for r in group)
    return out


def chart_data(groups,damage=None):
    points=[]
    for name,rows in groups.items():
        acc=accuracy(rows)
        configs={r["method"]:cell_config(r) for r in rows}
        quant=qaccuracy(rows) if name=="Основной" else None
        for k in KEYS:
            cfg=configs[k]
            def point(value,bits,setting):
                points.append(dict(method=KEYS.index(k)+1,group=setting,value=value,shared=bits["shared"],
                                   cost=bits["per_task"],color=COLORS[KEYS.index(k)]))
            point(acc[k],count(cfg),name)
            if quant:
                point(quant[k],qcount(cfg),"Q8")
            if name=="Основной" and damage:
                for key,bank,head,title in (("q4_head",32,4,"Q4 · голова"),("q4_both",4,4,"Q4 · оба"),
                                            ("q2_head",32,2,"Q2 · голова"),("q2_both",2,2,"Q2 · оба")):
                    result=damage[k]
                    point(result["baseline"]-result["quant"][key]["mean"],qcount(cfg,bank=bank,head=head),title)
    return points


def ledger(rows):
    costs=[]
    for k in KEYS:
        cfg=cell_config(next(r for r in rows if r["method"]==k))
        cost=count(cfg)
        a,b=cost["detail"]["shared"],cost["detail"]["per_task"]
        costs.append([LABEL[k],a["bank"],a["definitions"],b["addresses"],b["routes"],b["head"],
                      cost["shared"],cost["per_task"],*[number(count(cfg,t)["total"]/t,2) for t in (1,16,100)]])
    return table(["Вариант","Банк","L2","Адреса","Связи","Голова","Общие","Карта","N=1","N=16","N=100"],costs)


def balanced(groups):
    result=[]
    for name,t in [("Бюджет 1",1),("Бюджет 16",16)]:
        if name not in groups:continue
        rows=groups[name]
        report=compare(rows)
        shapes=[]
        budgets=set()
        for k in KEYS:
            cfg=cell_config(next(r for r in rows if r["method"]==k))
            budgets.add(count(cfg,t)["total"])
            shapes.append(f'{cfg["L"]} / {cfg["K"]} / '+(str(cfg["M"]) if cfg["hier"] else "–"))
        if len(budgets)!=1:
            raise ValueError("Unmatched full budget")
        size=number(budgets.pop()/8,0)
        d=report["contrasts"]["hl-ff"]
        detail=table(["Вариант","L / K / M","Точность, %","95% ДИ"],
                     [[LABEL[k],shapes[i],number(report["accuracy"][k]["mean"]),ci(report["accuracy"][k])]
                      for i,k in enumerate(KEYS)])
        effects=table(["Разность","п.п.","95% ДИ","ДИ × 4"],
                      [[k.replace("hl","4").replace("ff","1").replace("fl","2").replace("hf","3").replace("interaction","4−3−2+1"),
                        signed(v["mean"]),ci(v),ci(v,True)] for k,v in report["contrasts"].items()])
        result.append(f'''<div class="paper"><h3>{size} Б · N = {t}</h3>
        {detail}<p>4 − 1 = <b>{signed(d["mean"])}</b> п.п. · 95% ДИ {ci(d)}</p><details><summary>Четыре контраста</summary>{effects}</details></div>''')
    if not result:return ""
    return '''<h3>Одинаковый полный размер</h3>
    <p>Вторичная серия на четырёх задачах, десяти банках и пяти поддержках. В каждой паре таблиц показаны номинальные интервалы. В раскрываемом блоке есть поправка на четыре контраста внутри каждого бюджета.</p>
    <p>Подбор по длине упакованного файла при W64. L — число слоёв, K — размер банка, M — число определений. При N = 16 варьирует и глубина. Разница отражает всю конфигурацию в заданном лимите.</p><div class="duo">'''+"".join(result)+"</div>"


def head_panel(points,head,replay):
    from collections import defaultdict
    from export_head import size
    hashes=defaultdict(set)
    for r in head:hashes[r["task"],r["rep"]].add(r["pred_hash"])
    if len(hashes)!=20 or len(head)!=400 or any(len(v)!=20 for v in hashes.values()):
        raise ValueError("Unexpected direct head control repetitions")
    note="Цена прямой головы рассчитана по форме. Журналы контролей содержат предсказания без весов."
    if replay:
        acc=replay["accuracy"]
        if abs(points[-1]["value"]-acc["gpu"])>1e-7:
            raise ValueError("Head replay not paired to original")
        for b in (4,32):
            for n in (1,4,16,100):
                if replay["bits"][str(b)][str(n)]!=8*size(n,b):
                    raise ValueError("Bad packed head size")
        points.append(dict(method=5,group="Прямая голова Q4",value=acc["4"],shared=256,
                           cost=8*size(1,4)-256,color="#853099"))
        loss=replay["loss"]
        diff=replay["vs_hl"]
        note=f"""<b>Дополнительное сравнение после открытия теста.</b> HL с головой Q4 минус прямая голова Q4 даёт {number(-diff["mean"],3)} п.п. Парный 95% ДИ [{number(-diff["hi"],3)}; {number(-diff["lo"],3)}], с поправкой на две проверки [{number(-diff["hi_adj"],3)}; {number(-diff["lo_adj"],3)}]. При поправке интервал включает ноль.
        </p><p>У прямой головы после округления изменился класс в {number(replay["q4_changed"],0)} из {number(replay["n"],0)} ответов. При этом средняя потеря точности FP32 минус Q4 составила {number(loss["mean"],3)} п.п., 95% ДИ [{number(loss["lo"],3)}; {number(loss["hi"],3)}], с поправкой [{number(loss["lo_adj"],3)}; {number(loss["hi_adj"],3)}]. Веса и смещения имеют отдельные масштабы FP32.
        </p><p>В исходном контроле сохраняли только предсказания. При повторном обучении на GPU совпали хеши {replay["repeated"]} из 400 карт. После упаковки и распаковки FP32 на CPU получено {number(acc["32"],4)} %, отличий от исходного GPU {replay["different"]} из {number(replay["n"],0)} ответов."""
    rows=[]
    for name,method,group in [("Прямая · FP32",5,"Прямая голова FP32"),("№4 · FP32",4,"Основной"),
                              ("Прямая · Q4",5,"Прямая голова Q4"),("№4 · Q4 головы",4,"Q4 · голова")]:
        for p in points:
            if p["method"]!=method or p["group"]!=group:continue
            if replay and group=="Q4 · голова" and abs(p["value"]-acc["hl"])>1e-7:
                raise ValueError("HL replay mismatch")
            rows.append([name,number(p["value"],4),
                         *[number(p["shared"]+n*p["cost"],0) for n in (1,16,100)]])
    grid=table(["Схема","Тест, %","Бит · N=1","Бит · N=16","Бит · N=100"],rows)
    return f"""<h3>Сколько стоит прямая классификация тех же 64 входов</h3>
    {grid}
    <p>{note}</p>
    <p>У прямой головы 320 весов и пять смещений, ещё пять байтов меток на задачу и 256 бит общего заголовка. Банк ей не нужен.</p>
    <p class="caption">Seed библиотеки задаёт инициализацию прямой головы. В каждом из 20 сочетаний задачи и поддержки получено 20 разных хешей прогнозов. Во всех шагах доступны все 100 примеров поддержки. Парные интервалы учитывают четыре задачи, 20 инициализаций и пять поддержек. Запросы внутри задачи общие, число степеней свободы равно трём.</p>"""


def price_section(rows,eq1=None,eq16=None,damage=None,controls=(),replay=None):
    groups={"Основной":rows}
    if eq1:groups["Бюджет 1"]=eq1
    if eq16:groups["Бюджет 16"]=eq16
    data=chart_data(groups,damage)
    head=[r for r in controls if r["method"]=="head" and r["config"]["family"]=="control"]
    note=option=""
    if head:
        params={r["stats"]["params"] for r in head}
        if params!={325}:raise ValueError("Unexpected head shape")
        weight_bits=32*325+5*8
        score=100*mean(r["correct"]/r["n"] for r in head)
        data.append(dict(method=5,group="Прямая голова FP32",value=score,shared=256,cost=weight_bits,color="#853099"))
        option='<option value="5">Линейная голова</option>'
        note=head_panel(data,head,replay)
    return f'''<section id="price">
    <div class="eyebrow">Размер статической программы</div><h2>Сколько стоит ещё одна задача</h2>
    <p>График показывает среднюю точность CIFAR при 20 метках на класс. Число задач N меняет долю общей библиотеки в стоимости карты. Точность измерена на четырёх целевых категориях. На 16 и 100 задач переносится только расчёт цены.</p>
    <div class="paper"><div class="filters"><label>Число задач в пакете<select id="amortize">
    <option>1</option><option selected>16</option><option>100</option></select></label>
    <label>Показать<select id="priceMethod"><option value="0">Все варианты</option>
    {''.join(f'<option value="{i+1}">{escape(LABEL[k])}</option>' for i,k in enumerate(KEYS))}{option}</select></label></div>
    <div id="pricePlot"></div><div id="priceLegend"></div>
    {note}
    <p class="caption">Q8 — банк и голова в 8 битах. Для Q2 и Q4 показаны вторичные измерения CPU с теми же картами. «Оба» означает квантование банка и головы, «голова» оставляет банк в FP32.</p>
    <p class="caption">Линии соединяют измеренные конфигурации по возрастанию цены. Переход между точками может менять глубину, словарь и точность хранения. Каким будет качество при промежуточном размере, неизвестно.</p>
    <details><summary>Точные значения для всех показанных точек</summary><div id="priceTable"></div></details></div>
    <script type="application/json" id="priceData">{json.dumps(data,ensure_ascii=False)}</script>
    <details open><summary>Все расходы основной сетки в битах</summary><div class="paper">{ledger(rows)}</div>
    <p class="caption">Общая часть включает 256 бит на заголовок, форму, правило усреднения входа и флаги. На карту приходится ещё 8 бит на каждый ID класса. Учтено выравнивание до байта. Голова хранится в FP32. N = 1, 16, 100 показывают биты на задачу с долей общей части. Память активаций и плотных матриц исполнения учитывается отдельно.</p></details>
    {balanced(groups)}
    </section>'''


def support_plot(series):
    shots=sorted(series)
    values=[x for a in series.values() for x in a.values()]
    low=max(0,min(values)-1.25)
    high=min(100,max(values)+1.25)
    def X(i):return 66+334*i/(len(shots)-1)
    def Y(v):return 206-(v-low)/(high-low)*183
    parts=['<svg viewBox="0 0 447 250" role="img" aria-label="Точность по числу примеров на класс">']
    for i in range(5):
        y=low+i*(high-low)/4
        parts.append(f'<path d="M52 {Y(y)}H422" stroke="#d6dfe4"/><text x="43" y="{Y(y)+4}" text-anchor="end" font-size="13">{number(y,1)}</text>')
    for j,n in enumerate(shots):
        parts.append(f'<text x="{X(j)}" y="232" text-anchor="middle">{n}</text>')
    for z,k in enumerate(KEYS):
        co=COLORS[z]
        xy=[(X(j),Y(series[n][k])) for j,n in enumerate(shots)]
        line=" ".join(f"{x},{y}" for x,y in xy)
        style='stroke-dasharray="5 3"' if z in (0,2) else ''
        parts.append(f'<polyline points="{line}" {style} stroke="{co}" stroke-width="2.5" fill="none"/>')
        for j,(x,y) in enumerate(xy):
            parts.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{co}" stroke="white"><title>№{z+1} · {number(series[shots[j]][k])} %</title></circle>')
    return "".join(parts)+"</svg>"


def support_card(title,rows):
    shots=sorted(set(r["shot"] for r in rows))
    series={}
    details=[]
    for shot in shots:
        subset=[r for r in rows if r["shot"]==shot]
        comp=compare(subset)
        scores=series[shot]=accuracy(subset)
        d=comp["contrasts"]["hl-ff"]
        details.append([shot,*[number(scores[k]) for k in KEYS],signed(d["mean"]),ci(d)])
    return (f'<div class="paper"><h3>{title}</h3>'+
            (support_plot(series) if len(series)>1 else "")+
            table(["На класс","1","2","3","4","4 − 1","95% ДИ"],details)+'</div>')


def support_section(rows,domains):
    cards=[support_card("CIFAR-100 · пять классов",rows)]
    note=""
    if domains:
        for ds,title in [("fashion","MNIST → Fashion"),("mnist","Fashion → MNIST")]:
            cards.append(support_card(title,[r for r in domains if r["dataset"]==ds]))
        note="""<p>Перенос между MNIST и Fashion вторичен, поскольку при разработке использовались оба домена. В обоих направлениях при десяти примерах вариант 4 в среднем опережает вариант 1. При 50 и 200 примерах знак меняется. Все шесть номинальных интервалов для 4 − 1 включают ноль. В переносе с одежды на цифры при всех трёх объёмах по среднему лидирует плоская библиотека с обучаемыми связями.</p>
        <p class="caption">Каждое направление — одна задача, десять начальных банков и три фиксированные выборки целевых изображений. Интервалы описывают только изменчивость по инициализации и поддержке. Междоменное обобщение по ним оценить нельзя.</p>"""
    legend=" · ".join(f'<b style="color:{c}">{LABEL[k]}</b>' for k,c in zip(KEYS,COLORS))
    return f'''<section id="support"><div class="eyebrow">Объём поддержки</div>
    <h2>Что дают дополнительные метки</h2>
    <p>Для CIFAR результаты при 5 и 100 метках вторичны. Все интервалы в этом разделе номинальные. Решение при 20 метках опирается на приведённый в начале интервал с поправкой на четыре контраста.</p>
    <p>По горизонтали — число размеченных примеров на класс, по вертикали — точность в процентах. Уровни поддержки показаны на равных расстояниях. Разности и интервалы приведены в п.п. Сравнивайте линии внутри одной задачи.</p>
    <p>{legend}</p>
    <div class="duo">{cards[0]}<div class="paper"><h3>Где используются метки</h3>
    <p>В каждой задаче CIFAR различаются пять подклассов одной категории. Категория задаёт задачу, классы определяют цели. На этапе адаптации известна только размеченная поддержка. Для классификации на вход поступают пиксели.</p>
    <p>В междоменном опыте банк учится на одном наборе и замораживается. Для другого набора с десятью классами заново обучаются адреса, доступные маршруты и голова. Поддержка содержит целевые метки, поэтому это перенос с адаптацией.</p></div></div>
    <div class="duo">{"".join(cards[1:])}</div>{note}</section>'''


def check_equal(root,data):
    """Recover actual shared and private lengths from packets of one and four maps."""
    from export_replay import maps,group,pack,unpack
    body=[]
    all_checks=[]
    for n in [1,16]:
        folder=root/f"equal{n}"
        if not (folder/"models.jsonl.gz").is_file():continue
        packets={k:[] for k in KEYS}
        for r,m in maps(folder):
            if r["phase"]=="test" and r["seed"]==200 and r["rep"]==0:
                packets[r["method"]].append((r,m))
        for method,records in packets.items():
            records.sort(key=lambda v:v[0]["task"])
            if [r["task"] for r,m in records]!=[16,17,18,19]:
                raise ValueError("Missing frozen equal-budget maps")
            payload,audit=group(data,records,official=True)
            all_checks.extend(audit["tasks"])
            single={len(pack([m])) for m in unpack(payload)}
            if len(single)!=1:raise ValueError("Task length depends on addresses")
            each,rem=divmod(len(payload)-single.pop(),3)
            shared=len(payload)-4*each
            expected=count(records[0][1],n)
            if rem or expected["shared"]!=shared*8 or expected["per_task"]!=each*8:
                raise ValueError("Measured shared and per-task byte counts disagree")
            body.append([n,LABEL[method],shared,each,shared+each,len(payload),shared+n*each])
    if not body:return ""
    grid=table(["N","Метод","Общие","Карта","1 карта","4 карты","За N карт"],body)
    return f'''<details><summary>Сверка одинаковых бюджетов по длине двоичных файлов</summary>
    <p>Размеры в байтах. Для каждого метода взяли четыре реально обученные карты из первого банка и первой поддержки. Упаковали вместе, затем по отдельности. По разности размеров нашли цену одной дополнительной карты и вычли её для получения общей части. Все размеры совпали с формулой до байта.</p>
    <div class="paper">{grid}</div>
    <p>Сохранены четыре целевые карты каждого метода. Для 16 карт итог рассчитан по измеренным длинам частей. После распаковки заново выполнены {number(sum(x["n"] for x in all_checks),0)} предсказаний. Совпало {sum(x["match_hash"] for x in all_checks)} из {len(all_checks)} хешей ответов целых карт.</p></details>'''
