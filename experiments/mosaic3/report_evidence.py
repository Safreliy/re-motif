"""Additional evidence. Keep controls and exploratory work separate from the primary family."""
from collections import defaultdict
from statistics import mean
from report_base import KEYS,LABEL,number,percent,signed,table
from report_results import paired,ci,cell_config
from export_quant import qcount
from stats import compare


def routes_section(standard,common=None):
    parts=[]
    for control,method_data in [("Обычный старт",standard),("Общий старт",common)]:
        if not method_data:continue
        for k in ("fl","hl"):
            d=method_data[k]
            a,b=d["mean"]["initial"],d["mean"]["final"]
            g=d["gap_change_across_banks"]
            parts.append([control,LABEL[k],*[number(z[x]) for z in (a,b) for x in ("within","between")],
                          number(b["matched_rep"]),signed(g["mean"]),ci(g)])
    grid=table(["Инициализация","Метод","Старт · внутри","Старт · между","Итог · внутри","Итог · между",
                "Между · тот же повтор","Δ разрыва","95% ДИ"],parts)
    note=""
    if common:
        gap=common["hl"]["gap_change_across_banks"]
        note=f"""<p>С разных стартов итоговые маршруты различаются примерно в трёх из четырёх мест как между задачами, так и внутри одной. Если выровнять начало обучения, в варианте 4 межзадачное расстояние превышает расстояние внутри задачи на {number(gap["mean"])} п.п. В этом контроле пять банков и три поддержки. Двенадцать пар поддержек одной задачи имеют от одного до семи общих снимков из 100, в среднем 3,58. Между задачами совпадений нет. Сходство решений внутри задачи частично может объясняться общими примерами.</p>"""
    body=[]
    for k in KEYS:
        r=standard[k]["mean"]["reuse"]
        body.append([LABEL[k],*[number(r[x]) for x in ("types","entropy","effective_types","top_share",
                                                       "multi_layer","multi_task","all_tasks","share_both")]])
    types=table(["Метод","Типов","H, бит","2ᴴ","Топ, %","≥2 слоя","≥2 задачи","4 задачи","Доля повторов, %"],body)
    return f'''<section id="reuse"><div class="eyebrow">Специфика задач</div><h2>Меняются ли маршруты при смене задачи?</h2>
    <p>Сравниваем долю несовпадающих адресов второго входа в одинаковых местах, %. «Внутри» — разные выборки поддержки одной задачи. «Между» — разные задачи и разные номера выборки при том же банке. Дополнительно показаны разные задачи при одинаковом номере выборки.</p>
    <div class="paper">{grid}</div>
    <p class="caption">Разрыв — «между» минус «внутри». Δ разрыва, п.п., вычитает начальный разрыв из итогового. Положительное значение указывает на большую похожесть решений одной задачи после обучения. Интервалы описывают вариацию между банками при данных задачах и выборках. Пары карт зависимы.</p>
    {note}
    <h3>Повторяется ли одна и та же конструкция?</h3>
    <p>В каждом иерархическом банке все восемь определений различны и все восемь использованы на каждой целевой задаче. В плоской модели №2 на повторяющиеся в нескольких слоях и задачах четвёрки приходится лишь {number(standard["fl"]["mean"]["reuse"]["share_both"])} % размещений. Иерархия ограничивает доступный словарь, поэтому сама частота повторений ещё не показывает полезность.</p>
    <div class="paper">{types}</div>
    <p>Тип задаётся четырьмя адресами строк с сохранением порядка. Совпадающие определения считаются одним типом. Для каждого банка и номера поддержки объединены все четыре задачи. В таблице даны средние по таким наборам. Доля повторов показывает, сколько мест занимают типы, встречающиеся и в нескольких слоях, и на нескольких задачах. 2ᴴ — эффективное число типов.</p></section>'''


def damage_section(summary,rows):
    noise=[]
    q=[]
    for k in KEYS:
        d=summary[k]
        cfg=cell_config(next(r for r in rows if r["method"]==k))
        for p in (10,25,50,100):
            if not d.get("noise"):continue
            estimates=[d["noise"][t+str(p)] for t in ("all","bridges","matched","excess")]
            noise.append([LABEL[k],str(p)+" %",*[signed(a["mean"]) for a in estimates],
                          ci(estimates[3],True)])
        for key,v in d["quant"].items():
            b,part=key.split("_")
            bits=int(b[1:])
            cost=qcount(cfg,1,bits if part!="head" else 32,bits if part!="bank" else 32)
            if d["bits"][key]!=[cost["shared"],cost["per_task"]]:
                raise ValueError(f"Quantization size mismatch for {k} {key}")
            q.append([LABEL[k],b.upper(),dict(both="Оба",head="Голова",bank="Банк")[part],
                      number(d["baseline"]-v["mean"]),signed(v["mean"]),ci(v,True),
                      *[number(cost["shared"]/n+cost["per_task"],2) for n in (1,16,100)]])
    quant=summary["hl"]["quant"]["q4_head"]
    prices=[sum(a*b for a,b in zip(summary["hl"]["bits"][label],(1,16))) for label in ("raw","q4_head")]
    noise_table=table(["Вариант","Заменено","Все","Мосты","Контроль","Разница","ДИ с поправкой"],noise)
    size_table=table(["Вариант","Биты","Меняем","Точность, %","Потеря, п.п.","ДИ с поправкой","N=1","N=16","N=100"],q)
    return f'''<section id="damage"><div class="eyebrow">Устойчивость</div><h2>Повреждение адресов и округление весов</h2>
    <p>В каждом слое заменяем часть маршрутов случайными другими адресами. Отдельно повреждаем только мосты и столько же произвольных связей. Потеря — точность до вмешательства минус точность после, в п.п. Три повторения каждого повреждения усреднены внутри карты.</p>
    <p>При замене 10 % маршрутов варианта 4 точность падает на {number(summary["hl"]["noise"]["all10"]["mean"])} п.п. При замене всех маршрутов — на {number(summary["hl"]["noise"]["all100"]["mean"])} п.п.</p>
    <div class="paper">{noise_table}</div>
    <p class="caption">«Все» использует долю всех мест. «Мосты» использует ту же долю дальних связей. Разница равна потере на мостах за вычетом потери в контроле. 95% интервалы учитывают 32 сравнения.</p>
    <h3>Квантизация одной головы</h3>
    <p>Вариант 4 при 16 картах занимает {number(prices[0]//8,0)} Б. Если оставить банк в FP32, а веса головы и смещения хранить в четырёх битах с двумя масштабами, пакет занимает {number(prices[1]//8,0)} Б. Средняя потеря {number(quant["mean"],3)} п.п., скорректированный интервал {ci(quant,True)} п.п. Это эффект смены точности хранения внутри одного метода. Он не меняет исходного сравнения 4 − 1.</p>
    <p>После открытия теста дополнительно сравнили варианты с одинаковым округлением головы. У №4 против №1 экономия 58,1 % при 16 задачах и разность +2,411 п.п. Поправка на три сравнения даёт нижнюю границу −0,973 п.п., на четыре, как в основной серии, −1,346 п.п. Пограничный результат чувствителен к числу сравнений.</p>
    <details><summary>Все 28 проверок квантизации до 8, 4 и 2 бит</summary>
    <p>Масштабы банка, головы и смещений хранятся отдельно в FP32. Округление симметричное, у Q2 три уровня. Адреса не меняются. После восстановления вычисления остаются вещественными.</p>
    <div class="paper">{size_table}</div><p class="caption">N — число задач, цена указана в битах на задачу с учётом доли общей части. Поправка Бонферрони по 28 сравнениям.</p></details></section>'''


CONTROLS={
    "head":"Линейная голова на входе",
    "mlp":"MLP, 64 скрытых узла",
    "cnn":"CNN, 8 и 16 каналов",
    "free":"Свободные веса на том же графе",
    "scratch":"Вся L2-сеть с нуля",
    "random_graph":"Случайные фиксированные маршруты",
    "random_bank":"Случайная библиотека, масштаб по validation",
    "rms":"Случайная библиотека с нормами строк",
    "rms_defs":"Случайные строки с нормами, исходные L2",
    "random_defs":"Исходные строки, случайные L2",
    "cycled":"Сдвиг второй стадии определений",
    "frozen_map":"Замороженная новая карта, учится голова"}


def control_section(rows,controls):
    main={(r["task"],r["seed"],r["rep"]):r for r in rows if r["method"]=="hl"}
    groups=defaultdict(list)
    for r in controls:
        groups[r["config"]["family"],r["method"]].append(r)

    def paired_delta(r):
        ref=main[r["task"],r["seed"],r["rep"]]
        for key in ("support","query"):
            if ref[key]["ids_hash"]!=r[key]["ids_hash"]:
                raise ValueError("Controls must be paired")
        return 100*(ref["acc"]-r["acc"])

    body=[]
    deltas={}
    for k,name in CONTROLS.items():
        group=groups["control",k]
        if not group:continue
        v=paired(group,paired_delta,family=len(CONTROLS))
        deltas[k]=v
        r=group[0]
        params=r["stats"]["params"]//(1 if k in ("head","mlp","cnn") else r["batch_tasks"])
        body.append([name,number(100*mean(z["scores_train"] for z in group)),number(100*mean(z["acc"] for z in group)),
                     signed(v["mean"]),ci(v),ci(v,True),number(params,0),number(r["stats"]["mac"],0)])
    tbl=table(["Контроль","Поддержка, %","Тест, %","4 − контроль","95% ДИ","ДИ × 12","Обучается","MAC"],body)
    variants=[]
    for f,label in [("discrete","Только дискретные решения"),("shared","Общий банк варианта 4")]:
        selected=[r for k in KEYS for r in groups[f,k]]
        d=compare(selected)
        v=d["contrasts"]["hl-ff"]
        variants.append([label,*[number(d["accuracy"][k]["mean"]) for k in KEYS],signed(v["mean"]),ci(v)])
    variant_table=table(["Режим","1","2","3","4","4 − 1","Номинальный 95% ДИ"],variants)
    return f'''<section id="controls"><div class="eyebrow">Проверка альтернатив</div><h2>Что осталось бы без переноса?</h2>
    <p>Заменить связи в готовой карте и обучиться с другими связями — разные проверки. При адаптации со случайными фиксированными связями та же библиотека №4 даёт {number(100*mean(r["acc"] for r in groups["control","random_graph"]))} %. Разность в пользу обучаемых связей {signed(deltas["random_graph"]["mean"])} п.п. с интервалом {ci(deltas["random_graph"])}. Преимущество обучения связей не установлено.</p>
    <p>При случайных строках с теми же нормами и случайных определениях отличие от №4 составляет {signed(deltas["rms"]["mean"])} п.п. Убедительных свидетельств, что переносится именно полезная внутренняя структура обученного словаря, здесь нет.</p>
    <p>Все методы получают одинаковые пиксели и поддержку. Знак плюс означает преимущество варианта 4. Разности в п.п., показаны номинальные интервалы и дополнительная поправка Бонферрони на 12 контролей. Число обучаемых скаляров на задачу включает временные логиты выбора. MAC — число умножений с накоплением по рёбрам, включая классификатор.</p>
    <div class="paper">{tbl}</div>
    <p>Линейный контроль получает сразу 64 входа. MLP добавляет один слой с ReLU. У CNN два свёрточных слоя 3×3, за каждым ReLU и выбор максимума в окне 2×2. У всех трёх одинаковый размер входа и головы. Свободная сеть заменяет дискретные адреса на независимые веса и обучает связи. Вариант с нуля обучает свой банк и макросы по целевой поддержке.</p>
    <p>Случайные строки с контролем RMS сохраняют длину каждой исходной строки. В контроле со сдвигом вторая стадия циклически передаётся соседнему определению до адаптации. У случайного графа заморожены только маршруты. Контроль с замороженной картой оставляет исходные адреса новой задачи без изменения.</p>
    <h3>Чисто дискретная адаптация и общий словарь</h3>
    <div class="paper">{variant_table}</div>
    <p>В первой строке веса головы фиксированы. Каналы с одинаковым остатком по модулю числа классов суммируются с делением на корень из размера группы. Во второй строке все варианты используют один и тот же обученный банк №4. Плоские варианты не используют определения L2.</p></section>'''


def secondary_price(root,rows):
    from export_replay import maps,pack,unpack,count
    costs={}
    for row,m in maps(root/"secondary"):
        method=row["method"]
        if method not in ("ff","hl"):continue
        # Constant length for fixed shape. Repeated maps only check byte allocation.
        payload=pack([m]*16)
        expected=count(cell_config(row),16)["total"]
        if len(payload)*8!=expected or pack(unpack(payload))!=payload:
            raise ValueError("Wrong secondary payload")
        if costs.setdefault(method,expected)!=expected:
            raise ValueError("Inconsistent secondary shape")
    saving=1-costs["hl"]/costs["ff"]
    v=compare(rows)["contrasts"]["hl-ff"]
    return f"""<h3>Вторая серия v21 · №22 · 32 определения</h3>
    <p>При N=16 полная цена FF составляет {number(costs["ff"],0)} бит, HL — {number(costs["hl"],0)} бит. Экономия {number(saving*100,3)} % ниже порога 25 %. Разность 4 − 1 равна +{number(v["mean"],3)} п.п., скорректированный 95% ДИ [{number(v["lo_adj"],3)}; +{number(v["hi_adj"],3)}]. Нижняя граница выше −1 п.п., но экономии недостаточно. Интервал также содержит ноль.</p>
    <p class="caption">Поправка Бонферрони охватывает четыре контраста внутри v21. Она не учитывает поиск среди дополнительных конфигураций 18–24 и другие серии. Опыт исследовательский, основной вывод относится к v08. Цена при 16 картах — проекция, длина проверена упаковкой 16 копий реальной карты с общим банком. Использована голова FP32.</p>"""


def split_section(rows,secondary=None,root=None):
    groups=defaultdict(list)
    for r in rows:
        groups[r["config"]["family"]].append(r)
    if secondary:groups["secondary"]=secondary
    from report_results import EFFECTS
    body=[]
    full=[]
    topology=[]
    sensitivity=[]
    paired_limits=[]
    def bounds(v):
        return f'[{number(v["lo_adj"],3)}; {number(v["hi_adj"],3)}]'
    for family,g in sorted(groups.items()):
        d=compare(g)
        v=d["contrasts"]["hl-ff"]
        tasks=", ".join(map(str,d["levels"]["task"]))
        family=family.replace("split","S").replace("secondary","v21")
        for k,label in EFFECTS.items():
            value=d["contrasts"][k]
            full.append([family,label,signed(value["mean"]),ci(value),ci(value,True)])
        if family.startswith("S"):
            topology.append(d["contrasts"]["hl-hf"]["mean"])
            from stats import cube,interval,CONTRASTS
            from bits import count
            _,x=cube(g)
            line=[family]
            for contrast in ("hl-ff","hl-hf"):
                effect=d["contrasts"][contrast]
                joint=interval(x @ CONTRASTS[contrast],12)
                if contrast=="hl-ff":across=joint
                line.extend([number(effect["mean"],3),bounds(effect),bounds(joint)])
            paired_limits.append(line)
            costs={r["method"]:count(cell_config(r),16)["total"] for r in g}
            saving=1-costs["hl"]/costs["ff"]
            def status(effect):
                return "да" if saving>=.25 and effect["lo_adj"]>=-1 else "нет"
            sensitivity.append([family,percent(saving),number(v["lo_adj"],3),status(v),
                                number(across["lo_adj"],3),status(across)])
        body.append([family,tasks,*[number(d["accuracy"][k]["mean"]) for k in KEYS],
                     signed(v["mean"]),ci(v),ci(v,True)])
    tbl=table(["Серия","Целевые ID","1","2","3","4","4 − 1","95% ДИ","ДИ × 4"],body)
    effects=table(["Серия","HL − FF","ДИ × 4","ДИ × 12","HL − HF","ДИ × 4","ДИ × 12"],paired_limits)
    limits=table(["Серия","Экономия","Граница × 4","Оба условия","Граница × 12","Оба условия"],sensitivity)
    contrasts=table(["Серия","Контраст","Δ, п.п.","95% ДИ","ДИ × 4"],full)
    return f'''<section id="splits"><div class="eyebrow">Вторичные опыты</div>
    <h2>Устойчивость к разбиению</h2>
    <div class="paper">{tbl}</div>
    <h3>Совместный эффект и отдельный эффект обучения связей</h3>
    <div class="paper">{effects}</div>
    <p class="caption">Разности в п.п. и 95% интервалы Бонферрони. Слева сравнение с плоской фиксированной картой, справа с фиксированной картой L2. Для каждого контраста показаны поправки внутри разбиения и для трёх разбиений вместе.</p>
    <p>В S1–S3 вариант 4 опередил 1 по средней точности, но все три интервала с поправкой содержат ноль. При сохранении L2 обучение связей вместо фиксированной схемы дало в порядке S1, S2 и S3 соответственно {", ".join(signed(z) for z in topology)} п.п. Здесь среднее каждый раз немного ниже, чем у варианта 3.</p>
    <h3>Как выбор поправки меняет вывод о сжатии</h3>
    <div class="paper">{limits}</div>
    <p>Условия сжатия — экономия не менее 25 % при 16 задачах и нижняя граница 4 − 1 не ниже −1 п.п. При четырёх сравнениях внутри каждой серии проходят S1 и S3. В проверке чувствительности учитываем вместе 12 сравнений трёх разбиений. Тогда оба условия выполняются только у S1. Эти разбиения вторичны, основной вывод по категориям 16–19 сохраняется.</p>
    <details><summary>Все контрасты на дополнительных разбиениях и в v21</summary>
    <div class="paper">{contrasts}</div><p class="caption">Для каждой серии четыре категории, десять банков и пять поддержек. Поправка на четыре сравнения применяется отдельно внутри каждой серии. Одновременного покрытия по всем сериям она не обеспечивает.</p></details>
    {secondary_price(root,secondary) if secondary else ""}
    <p>В S1–S3 каждая новая четвёрка целей меняется местами с категориями 16–19 при обучении отдельной библиотеки. У любых двух разбиений совпадают восемь из двенадцати исходных категорий. У S1 и S2 общие категории 8–11 и 16–19, у S1 и S3 — 4–7 и 16–19, у S2 и S3 — 0–3 и 16–19. Отбор везде опирается на одни и те же категории 12–15. Новые цели уже участвовали в разработке на стороне источника. Поэтому интервалы серий сохраняются отдельно от основного.</p></section>'''


def contribution_section(data):
    from export_shapley import attribution
    tasks=data["tasks"]
    sources=[r for r in tasks.values() if r["source"]]
    targets=[r for r in tasks.values() if not r["source"]]
    for r in tasks.values():
        expected=attribution([100*n/r["n"] for n in r["correct"]])
        if max(abs(a-b) for a,b in zip(expected,r["shapley"],strict=True))>1e-8:
            raise ValueError("Inconsistent Shapley values")
    n=len(data["defs"])
    rows=[]
    for k,pair in enumerate(data["defs"]):
        def avg(group,key):
            return mean(r[key][k] for r in group)
        shape=" → ".join("["+", ".join(map(str,v))+"]" for v in pair)
        rows.append([k,shape,number(avg(sources,"count"),1),number(avg(targets,"count"),1),
                     signed(avg(sources,"shapley")),signed(avg(targets,"shapley")),
                     signed(avg(targets,"leave_one_out"))])
    detail=[]
    for task,r in tasks.items():
        detail.append([task,number(100*r["correct"][0]/r["n"]),number(100*r["correct"][-1]/r["n"]),
                       *[signed(v) for v in r["shapley"]]])
    grid=table(["ID","Строки A → B","Мест · исх.","Мест · цел.","φ · исх.","φ · цел.","Удаление · цел."],rows)
    allrows=table(["ID задачи","Пустая, %","Полная, %",*[f"φ{k}" for k in range(n)]],detail)
    match=sum(r["hash_matches"] for r in tasks.values())
    return f'''<section id="contributions"><div class="eyebrow">Один банк · все сочетания</div>
    <h2>Вклад восьми общих определений</h2>
    <p>На тех же картах варианта 4 при seed 200 и первой поддержке перебраны все 256 наборов включённых ID. Веса, адреса и голова фиксированы. Отключённые блоки дают нулевой вклад. φ — средняя прибавка точности в п.п. от включения типа по всем порядкам добавления. Сумма значений Шепли равна разности между полной и пустой картами.</p>
    <div class="paper">{grid}</div>
    <p class="caption">Исходные 12 задач оценены на отложенной части train, четыре целевые — на test. Число мест и вклад усреднены по соответствующим задачам. «Удаление» — потеря при отключении одного типа из полной карты. Она может отличаться от φ из-за взаимодействий. С журналами GPU совпали {match} из {len(tasks)} хешей полных предсказаний.</p>
    <p>В этом банке макрос №5 имеет наибольший средний вклад и на исходных, и на новых задачах. Чаще всего в новых картах встречается №2. Частота и средний вклад дают разный порядок. На уровне отдельной задачи вклад может менять знак.</p>
    <details><summary>Вклад на каждой задаче</summary><div class="paper">{allrows}</div></details>
    <p>Анализ добавлен после общей заморозки и запланирован до получения карт. Он иллюстрирует конкретный банк. Для выводов о пользе переноса нужны отдельно обученные контроли.</p></section>'''


def control_overview(rows,controls):
    cells={(r["task"],r["seed"],r["rep"]):r for r in rows if r["method"]=="hl"}
    ref=100*mean(r["acc"] for r in cells.values())
    body=[]
    for method,label in (("random_graph","Случайные фиксированные связи"),
                         ("rms","Случайная библиотека с теми же нормами строк"),
                         ("rms_defs","Случайные строки тех же норм, исходные L2"),
                         ("head","Линейная голова на пикселях"),
                         ("mlp","MLP"),("cnn","CNN")):
        group=[r for r in controls if r["method"]==method and r["config"]["family"]=="control"]
        d=paired(group,lambda r:100*(cells[r["task"],r["seed"],r["rep"]]["acc"]-r["acc"]),12)
        body.append([label,number(ref-d["mean"]),signed(d["mean"]),ci(d),ci(d,True)])
    grid=table(["Контроль","Тест, %","4 − контроль","95% ДИ","ДИ × 12"],body)
    damage=paired(cells.values(),lambda r:r["ablations"]["initial_pp"])
    return f'''<h3>Без обучения связей получается столько же?</h3>
    <p>При случайных связях, зафиксированных с самого начала, адреса и голова успевают к ним приспособиться. По точности этот контроль близок к варианту 4. Если вернуть начальные связи <em>после</em> адаптации готовой карты, она теряет {number(damage["mean"])} п.п., 95% интервал {ci(damage)}. Это показывает зависимость решения от связей, но ещё не доказывает пользу их обучения.</p>
    <div class="paper">{grid}</div>
    <p>Все восемь определений повторяются на новых задачах. Однако даже случайный словарь с теми же нормами строк даёт близкий результат. Линейная голова на том же входе, MLP и CNN в среднем точнее всех четырёх вариантов. Разности в п.п. Последняя колонка учитывает 12 сравнений с контролями. <a href="#controls">Полная таблица и режим без обучения весов</a></p>'''
