"""Render matched hard predictions. Estimates come from the independent audit."""
import json
import math
from html import escape
from report_parts import number as fmt, table, bars

DOMAINS={"c100":"CIFAR-100","c10":"CIFAR-10"}
EFFECTS={"growth_spatial":"Рост при связях","space_base":"Связи при базе","space_growing":"Связи при росте",
         "growth_local":"Рост при изоляции","interaction":"Взаимодействие"}
NAMES={"spatial_growth":"Связи и рост","spatial_static":"Связи и база","local_growth":"Изоляция и рост",
       "local_static":"Изоляция и база","iv_static":"IV · база","iv_grow":"IV · рост","iv_growth":"IV · рост",
       "fixed":"Карта зафиксирована","randomize":"Переставлены веса","free":"Свободные веса",
       "discrete":"Только карта","cnn":"CNN","cnn_aug":"CNN с аугментацией","linear_q4":"Линейная Q4"}
TASKS={"c12":"Средние млекопитающие","c13":"Моллюски, раки и другие беспозвоночные",
       "c14":"Люди","c15":"Рептилии","c16":"Мелкие млекопитающие",
       "c17":"Деревья","c18":"Транспорт I","c19":"Транспорт II"}


def interval(bounds):
    return f'[{fmt(bounds[0],3)} … {fmt(bounds[1],3)}]'


def delta(entry):
    return fmt(entry["mean"],3,True)


def paired(data):
    records = data["effects"]
    methods = data["methods"]
    for key in EFFECTS:
        v=records[key]
        assert v["rectangle"] and not v["unpaired"]
        expected=sum(methods[m]["mean"]*w for m,w in v["terms"].items())
        assert abs(expected-v["mean"])<1e-6
        assert v["family"]==(4 if key=="growth_spatial" else 8)
    return records


def effect_chart(effects):
    extent = max(2,math.ceil(max(abs(b) for v in effects.values() for b in v["ci_adjusted"])))
    def ratio(x):
        return 50+50*x/extent
    html=[]
    for key,title in EFFECTS.items():
        item=effects[key]
        channels=[]
        for band in ("ci_adjusted","ci95"):
            low,high=item[band]
            channels.append(f'<i class="{band}" style="left:{ratio(low):.4f}%;width:{ratio(high)-ratio(low):.4f}%"></i>')
        label = f'{title}, {delta(item)} п.п., ДИ 95% {interval(item["ci95"])}, с поправкой {interval(item["ci_adjusted"])}'
        html.append(f'''<div class="efRow" title="{label}"><span>{title}</span><div>
        {"".join(channels)}<em style="left:{ratio(item['mean']):.4f}%"></em></div><b>{delta(item)}</b></div>''')
    return f'''<div class="forest">{"".join(html)}<div class="efRow scale"><span></span><div><span>−{extent}</span><span>0</span><span>+{extent}</span></div><span>п.п.</span></div></div>'''


def interpretation(e):
    parts=[]
    for slug,title in [("space_base","Связи при базе"),("space_growing","Связи при росте"),("interaction","Взаимодействие")]:
        v=e[slug]
        low,high=v["ci_adjusted"]
        result=("выше" if low>0 else "ниже" if high<0 else None)
        phrase=("весь интервал "+result+" нуля") if result else "интервал включает ноль"
        parts.append(f'{title} дают {delta(v)} п.п. {interval(v["ci_adjusted"])}, {phrase}.' if slug!="interaction" else
                     f'{title} составляет {delta(v)} п.п. {interval(v["ci_adjusted"])}, {phrase}.')
    return " ".join(parts)


def main_domain(key,data,costs):
    m=data["methods"]
    e=paired(data)
    primary=e["growth_spatial"]
    matrix=[]
    for setup,prefix,effect in (("Есть","spatial","growth_spatial"),("Отключены","local","growth_local")):
        matrix.append([setup,fmt(m[prefix+"_static"]["mean"],3),fmt(m[prefix+"_growth"]["mean"],3),delta(e[effect])])
    gain=primary["mean"]>=2 and primary["ci_adjusted"][0]>0
    conclusion="Порог точности пройден." if gain else "Порог точности не пройден."
    base=costs["spatial_static"]["bits16"]
    grown=costs["spatial_growth"]["bits16"]
    economy=100*(1-grown/base)
    low=primary["ci_adjusted"][0]
    noninferior="выше" if low>-1 else "не выше"
    size="Порог экономии пройден." if economy>=25 and low>-1 else "Порог экономии не пройден."
    rows=[[title,delta(e[k]),interval(e[k]["ci95"]),interval(e[k]["ci_adjusted"])] for k,title in EFFECTS.items()]
    return f'''<article><h3>{DOMAINS[key]}</h3>
        <p>{primary["cells"]} пар · {len(primary["axes"][0])} {"задач по 5 классов" if key=="c100" else "задача на 10 классов"}</p>
        {table(["Связи","База, %","Рост, %","Δ роста, п.п."],matrix,[0])}
        {effect_chart(e)}
        <p class="note"><b>Рост при связях {delta(primary)} п.п.</b>Парный ДИ 95% {interval(primary["ci95"])}, с поправкой {interval(primary["ci_adjusted"])}. {conclusion}</p>
        <p><b>При 16 задачах</b> стоимость в битах на задачу составляет {fmt(base,1)} для базы и {fmt(grown,1)} для роста. Экономия {fmt(economy,2,True)}% при требуемых ≥25%. Нижняя граница {noninferior} −1 п.п. {size}</p>
        <p class="small">{interpretation(e)}</p>
        <details class="ciGrid"><summary>Интервалы и эффекты, п.п.</summary>
        {table(["Эффект","Разность","ДИ 95%","С поправкой"],rows,[0])}</details>
        </article>'''


def summaries(data):
    rows=[]
    for key,title in TASKS.items():
        m=data["c100"]["methods"]
        if key not in m["spatial_static"]["per_task"]:
            continue
        e=data["c100"]["effects"]
        rows.append([key+" · "+title,*(fmt(m[branch]["per_task"][key],3) for branch in NAMES if branch in
                      ("spatial_static","spatial_growth","local_static","local_growth")),
                     *(fmt(e[effect]["per_task"][key],3,True) for effect in
                        ("growth_spatial","space_base","space_growing","interaction"))])
    return f'''<h3>Восемь отдельных задач CIFAR-100</h3>
        <p>Для каждой категории усредняем точность по банкам и поддержкам. Каждая модель видит одинаковые 500 тестовых изображений данной задачи. Результаты по категориям описательные.</p>
        {table(["Категория","Связи + рост, %","Связи + база, %","Изоляция + рост, %","Изоляция + база, %","Рост при связях","Связи при базе","Связи при росте","Взаимодействие"],rows)}
        <p class="small">Последние четыре столбца указаны в процентных пунктах.</p>'''


def controls(domain,data,costs):
    m=data["methods"]
    order=sorted(m,key=lambda k:-m[k]["mean"])
    chart=bars([(NAMES.get(k,k),m[k]["mean"],"" if k=="spatial_growth" else "gray") for k in order],digits=3)
    detail=""
    if "free" in m:
        row=costs["free"]
        assert row["images"]==40960 and row["shared"]==0
        detail=f'''<p class="note"><b>Свободные веса · {fmt(row["acc"],3)}%</b>После 160 шагов выбора карты и обучения головы добавили 160 шагов настройки индивидуальных весов графа. Всего {fmt(row["images"],0)} показов. Измеренное время обоих этапов в среднем {fmt(row["fit_s"],3)} с. На задачу нужно {fmt(row["private"],0)} бит для личных весов тела и состояния нормализации. Вместе с картой, головой и описанием — {fmt(row["personal"],0)} бит.</p>'''
    return f'''<article class="vbars"><h3>{DOMAINS[domain]}</h3>{chart}{detail}</article>'''


def extra_controls(d,setups,costs):
    lines=[]
    for k in ("K20","K100","K500","full"):
        if d not in setups.get(k,{}):
            continue
        item=setups[k][d]
        e=paired(item)
        rows=[]
        from report_budget import ORDER
        for name in ORDER:
            if name not in item["methods"]:
                continue
            q=item["methods"][name]
            b=costs[k][d][name]
            assert b["cells"]==q["cells"] and abs(q["mean"]-b["acc"])<1e-6
            rows.append([NAMES[name],str(q["cells"]),fmt(q["mean"],3),interval(q["ci95"]),
                         fmt(b["images"],0) if b.get("images") is not None else "—",
                         fmt(b["fit_s"],3),fmt(b["infer_us"],2),fmt(b["mac"]/1e6,4),
                         *[fmt(b[key],0) for key in ("bits1","bits16","bits100")]])
        condition="Весь train" if k=="full" else ("K500¹" if k=="K500" and d=="c100" else k)
        lines.append(f'<details class="ciGrid"><summary>{condition} · эффекты, методы и расходы</summary>'+
                     table(["Эффект","Δ, п.п.","ДИ 95%"],[[title,delta(e[i]),interval(e[i]["ci95"])] for i,title in EFFECTS.items()],[0])+
                     table(["Метод","Ячеек","Top-1, %","ДИ 95%","Показов","Адаптация, с","Вывод, мкс","Млн MAC","Бит · 1","Бит · 16","Бит · 100"],rows,[0,1])+
                     '</details>')
    return "".join(lines)


def cnn_pairs(setups,comparisons):
    assert comparisons["direction"]=="V minus CNN augmented, pp"
    assert comparisons["intervals"]=="paired unadjusted 95%"
    rows=[]
    for d,label in DOMAINS.items():
        for k in ("K20","K100","K500","full"):
            if d not in comparisons["results"].get(k,{}):
                continue
            estimates=comparisons["results"][k][d]
            methods=setups[k][d]["methods"]
            condition="Весь train" if k=="full" else ("K500¹" if d=="c100" and k=="K500" else k)
            row=[label,condition,fmt(methods["cnn_aug"]["mean"],3)]
            for method in ("spatial_static","spatial_growth"):
                point=methods[method]["mean"]
                e=estimates[method]
                assert e["cells"]==methods[method]["cells"]==methods["cnn_aug"]["cells"]
                assert abs(point-methods["cnn_aug"]["mean"]-e["mean"])<1e-6
                if k=="K20":
                    assert e["mean"]>0 and e["ci95"][0]<0<e["ci95"][1]
                if k=="K100":
                    assert e["ci95"][1]<0
                row.extend([fmt(point,3),delta(e),interval(e["ci95"])])
            rows.append(row)
    return f'''<h3>Обучение с нуля и перенос при разном числе примеров</h3>
        <p>На K20 в обоих наборах средние точности обеих пространственных моделей V выше, чем у CNN с аугментацией. Этот порядок наблюдается и у базовой библиотеки. Все четыре интервала разностей на K20 включают ноль. На K100 средняя точность CNN выше, все четыре интервала лежат ниже нуля. Смена порядка средних сама по себе не подтверждает взаимодействие метода с размером поддержки.</p>
        {table(["Набор","Примеров","CNN+, %","База, %","База − CNN+","ДИ 95%","Рост, %","Рост − CNN+","ДИ 95%"],rows)}
        <p class="small">CNN+ обучали с аугментациями с нуля на целевой поддержке. В V использован банк, ранее обученный на десяти исходных задачах. В каждой паре совпадают целевые примеры, но различаются предобучение и затраты. Эти сравнения добавлены после просмотра результатов. Тестовые изображения общие для разных K. Разности в процентных пунктах и парные 95% интервалы из stats_cnn.json даны для описания, без поправки на множественные сравнения.</p>'''


def extra_rows(data,extra,costs,comparisons):
    setups=dict(extra,K100=data)
    complete=costs["full"]["c10"]
    def outcome(key):
        row=complete[key]
        return f'{fmt(row["acc"],3)}% за {fmt(row["images"],0)} показов'
    largest=max(abs(v["effects"]["growth_spatial"]["mean"]) for domain in extra.values() for v in domain.values())
    result=[]
    for d,name in DOMAINS.items():
        rows=[]
        for k in ("K20","K100","K500","full"):
            if d not in setups.get(k,{}):
                continue
            item=setups[k][d]
            effect=item["effects"]["growth_spatial"]
            label="Весь train" if k=="full" else ("K500¹" if k=="K500" and d=="c100" else k)
            rows.append([label,str(effect["cells"]),fmt(item["methods"]["spatial_static"]["mean"],3),
                         fmt(item["methods"]["spatial_growth"]["mean"],3),delta(effect),interval(effect["ci95"]),
                         delta(item["effects"]["space_base"]),delta(item["effects"]["space_growing"])])
        result.append(f'<article><h3>{name}</h3>'+table(["Поддержка","Пар","База, %","Рост, %","Δ роста, п.п.","ДИ 95%","Связи · база","Связи · рост"],rows,[1])+extra_controls(d,setups,costs)+'</article>')
    return f'''<section class="section" id="supports"><p class="eyebrow">Перенос · описательные срезы</p><h2>Размер поддержки</h2>
        <p class="lead">В сводке показана пространственная пара. Два правых столбца дают разность точностей при включении связей в процентных пунктах. В раскрывающихся таблицах показаны все контроли, время пакетного вывода на изображение и стоимость на задачу при N = 1, 16 и 100. K обозначает число доступных примеров на класс. Показы учитывают повторные предъявления изображений за обучение одной целевой задачи. Общее обучение банка здесь исключено. Для прямого решения линейной задачи число показов не приводится.</p>
        {"".join(result)}
        {cnn_pairs(setups,comparisons)}
        <p>В дополнительных условиях смена библиотеки при наличии связей изменила среднюю точность максимум на {fmt(largest,3)} п.п. по модулю. При смене масштаба поддержки направление разности меняется. Интервалы 95% приведены для отдельных срезов, без общей поправки на сравнение размеров поддержки. Вывод о главной паре основан на K100.</p>
        <p>На всём train CIFAR-10 CNN с аугментацией получила {outcome("cnn_aug")}. При замороженном банке рост дал {outcome("spatial_growth")}. Дальнейшая настройка всех весов довела точность до {outcome("free")} суммарно. У последнего метода каждый экземпляр хранит собственные веса. Эти средние описывают режимы с разным бюджетом.</p>
        <p class="small">¹ Для CIFAR-100 ровно 500 примеров на класс остались у c12, c15 и c19. Эта строка использует те же результаты, что и весь очищенный train, с ограничением на три категории. После очистки по всем восьми категориям осталось 19 991 изображение, по 498–500 на класс. В CIFAR-10 осталось 49 999. Для всего train доступна одна поддержка на банк. При полном train CIFAR-10 адаптация графа увеличена до 512 шагов, окно выбора занимает шаги 257–384. Поэтому эффект размера выборки здесь не изолирован. Во всех режимах контроль со свободными весами получает ещё столько же шагов после фиксации карты.</p></section>'''


def headline_comparison(data,costs):
    rows=[]
    labels={"spatial_static":"V · база","spatial_growth":"V · рост","iv_static":"IV · база","iv_grow":"IV · рост",
            "cnn":"CNN","cnn_aug":"CNN с аугментацией"}
    for key,label in labels.items():
        row=[label]
        for d in DOMAINS:
            v=costs[d][key]
            row.extend([fmt(data[d]["methods"][key]["mean"],3),fmt(v["bits16"]/1000,2)])
        for n in (1,16,100):
            times=[costs[d][key]["fit_s"]+costs[d][key].get("source_s",0)/n for d in DOMAINS]
            row.append(" / ".join(fmt(t,2) for t in times))
        rows.append(row)
    return f'''<h3>Сравнение с IV и свёрточными сетями</h3>
    <p>По точности обе пространственные ветви V опережают IV и уступают обеим CNN. Уже базовая V опережает IV с ростом. Разницу между поколениями нельзя приписать росту словаря. Одновременно изменились пространственные связи, признаки, обучение и стоимость.</p>
    {table(["Метод","C100, %","кбит · 16","C10, %","кбит · 16","с · 1","с · 16","с · 100"],rows,[0,1])}
    <p class="small">После точности каждого набора указан размер в тысячах бит на задачу при N = 16. Последние три столбца показывают секунды обучения на задачу для CIFAR-100 / CIFAR-10 при N = 1, 16, 100. К времени адаптации добавлена доля времени обучения словаря, для IV взята из журналов IV. Общий исследовательский поиск не включён.</p>
    <p>CNN обучали с нуля 400 шагов на задачу. В V один банк обучали 3 000 шагов сразу на десяти исходных задачах, затем для каждой новой задачи выполняли 160 шагов адаптации. При 16 задачах время V с учётом банка больше времени CNN, при 100 — меньше. Это описательное сравнение при разных вычислительных бюджетах. В запуске V CNN с аугментацией на CIFAR-100 достигла {fmt(costs["c100"]["cnn_aug"]["acc"],3)}%. В IV результат составлял 63,593%.</p>'''


def results(data,costs):
    return f'''<section id="results" class="section">
        <p class="eyebrow">Основная проверка · K100 · жёсткие карты</p>
        <h2>Что дают связи и что добавляет рост</h2>
        <p class="lead">В каждой строке меняется библиотека. В каждом столбце с точностью меняется доступ к соседним патчам. Главная пара находится в верхней строке каждой таблицы.</p>
        <div class="split big">{"".join(main_domain(d,data[d],costs[d]) for d in DOMAINS)}</div>
        <p class="small">Точка показывает разность точностей в процентных пунктах. Толстая линия — парный 95% интервал, тонкая — интервал с поправкой Бонферрони, 98,75% для роста при связях и 99,375% для четырёх вторичных эффектов. Взаимодействие равно эффекту роста при связях за вычетом эффекта роста при изоляции.</p>
        <p class="note"><b>Что именно сравнивает главная пара</b>Все 30 новых типов используются на обеих сетках в каждой из 27 карт своего банка. Частые вызовы сами по себе не доказывают пользу для классификации. У каждого варианта по 120 оценок на исходных задачах в одной топологии. Из-за совпадения правок одного родителя у базы было 60 разных вмешательств, у роста 120. База разрешала переназначение маршрутов внутри неизменного словаря. Разность относится к двум процедурам целиком. Отделить чистый вклад словаря от ширины поиска по ней нельзя.</p>
        <p>Критерий победы по точности требует как минимум +2 п.п. и положительной нижней границы после поправки. Для альтернативного критерия нужен выигрыш в битах от 25% при 16 задачах и нижняя граница выше −1 п.п. У этой пары одинаковые размеры вещественных весов и голов. При росте добавляется описание типов, а ширина идентификатора маршрута может только увеличиться. Экономия в основном кодеке невозможна.</p>
        {headline_comparison(data,costs)}
        {summaries(data)}
        <h3>Сопоставление с контролями</h3>
        <p>Все методы получили те же поддержки. Ранжирование по средней точности описательное. Время, размер и число операций различаются.</p>
        <div class="split big compare">{"".join(controls(d,data[d],costs[d]) for d in DOMAINS)}</div>
        <details class="ciGrid"><summary>Как отличались условия обучения</summary>
          <p>Четыре контроля V используют тот же исходный пространственный банк с ростом. В первом оставили карту неизменной и обучали только голову. Во втором случайно переставили активные веса каждого примитива, сохранив норму и маску ненулевых позиций. Затем заново выбрали карту и голову.</p>
          <p>В варианте «Только карта» вещественные параметры, включая случайную начальную голову, оставались неизменными. Градиент использовался для ранжирования дискретных замен. Пакет замен принимали при уменьшении потерь на тех же примерах, без аугментаций. В варианте «Свободные веса» после выбора маршрутов разорвали общность коэффициентов между вызовами и продолжили обучение всех весов с неизменной картой.</p>
          <p>Контроль IV считает один и тот же локальный граф отдельно для 64 плиток. Из 32 карт выбирали по отложенной части поддержки, затем обновляли гребневую регрессию на всех доступных примерах. Линейный контроль Q4 решает задачу гребневой регрессии над 3 072 входами и хранит коэффициенты по 4 бита. Обе RGB CNN обучались с нуля 400 шагов по 128 изображений, одна из них с аугментациями.</p>
        </details>
        </section>'''


CSS="""
#results article{min-width:0}
.forest{margin:1.8rem 0}
.efRow{display:grid;grid-template-columns:minmax(130px,1.1fr) 2fr 64px;font-size:.84rem;align-items:center;min-height:34px;gap:12px}
.efRow>div{position:relative;height:100%;border:1px solid var(--line);border-block:0;background:linear-gradient(to right,transparent 49.8%,#94aba8 49.8%,#94aba8 50.2%,transparent 50.2%)}
.efRow i,.efRow em{position:absolute;top:50%;background:#367966;transform:translateY(-50%);height:2px;border-radius:12px}
.efRow i.ci95{height:6px;background:#27785f}
.efRow em{width:12px;height:12px;background:var(--navy);border:1.5px solid white;transform:translate(-50%,-50%)}
.efRow b,.efRow.scale{font:600 .84rem var(--mono);text-align:right}
.efRow.scale>div{display:flex;justify-content:space-between;align-items:center;border:0;background:none;color:var(--muted)}
.ciGrid summary{padding:.9rem 0;font-weight:600;cursor:pointer;color:var(--green)}
.ciGrid table{font-size:.8rem}.ciGrid td,.ciGrid th{padding:10px 8px}
.compare .vbar{grid-template-columns:minmax(110px,1.2fr) 1.7fr 80px}
@media(max-width:560px){#results article>.overflow :is(td,th){padding:10px 7px;font-size:.8rem}.efRow{gap:5px;grid-template-columns:118px 1fr 57px}.efRow,.efRow b,.efRow.scale{font-size:.77rem}}
"""


def render(args,trace):
    data=json.loads(args.stats.read_bytes())
    effects=[paired(data[d])["growth_spatial"] for d in DOMAINS]
    passed=[DOMAINS[d] for d,item in zip(DOMAINS,effects) if item["mean"]>=2 and item["ci_adjusted"][0]>0]
    lead=("Рост прошёл порог точности на "+" и ".join(passed)+"." if passed else
          "На обоих наборах данных связи между патчами повысили точность при обоих словарях. Рост библиотеки не прошёл ни один из двух порогов.")
    metrics=[(delta(e)+" п.п.","изменение точности при росте со связями · "+DOMAINS[d].replace("-","‑")) for d,e in zip(DOMAINS,effects)]
    metrics.append((delta(data["c100"]["effects"]["space_base"])+" п.п.","изменение точности от межпатчевых связей при базовых типах · CIFAR-100"))
    costs=json.loads(args.budget.read_bytes())
    body=results(data,costs)
    if getattr(args,"extra",None):
        budgets=json.loads(args.extra_budget.read_bytes())
        budgets["K100"]=json.loads(args.budget.read_bytes())
        body+=extra_rows(data,json.loads(args.extra.read_bytes()),budgets,json.loads(args.cnn_pairs.read_bytes()))
    import report_budget,report_resources,report_reuse,report_audit,report_errors
    observed=json.loads(args.reuse.read_bytes())
    assert report_reuse.verify(observed,sorted(args.manifest.parent.glob("t100m*.zip")))==270
    lineage=report_reuse.render(observed,args.individual,args.runs,json.loads(args.lifetime.read_bytes()))
    confirmation=report_audit.confirmation(json.loads(args.confirmation.read_bytes()))
    manifest=json.loads(args.manifest.read_bytes())
    if len(manifest["plans"])<61:
        body='<aside class="section"><p class="note"><b>Промежуточная сборка</b>Сводка K100 готова. Дополнительные размеры поддержки, телеметрия и независимые повторы ещё пополняются.</p></aside>'+body
    audit=report_audit.provenance(args.runs,manifest)+report_audit.replay(manifest,json.loads(args.js_check.read_bytes()),args.runs)
    report_budget.check(data,costs)
    errors=json.loads(args.errors.read_bytes())
    report_errors.check(errors,data)
    return dict(errors=report_errors.render(errors,trace),lineage=lineage,confirmation=confirmation,audit=audit,budget=report_budget.render(costs,json.loads(args.free_audit.read_bytes())),resources=report_resources.render(args.monitor,args.ledger),
                extra_nav=[("budget","Цена"),("resources","RTX")],
                script=report_resources.script(args.monitor,costs),status="Перенос · K100", title="Связи между патчами и рост библиотеки",lead=lead,
                metrics=metrics,body=body,css=CSS+report_resources.CSS+report_errors.CSS)
