"""Train-only interventions. Kept separate from the official test tables."""
from report_atlas import task_name
from report_growth import fmt, table
from report_extra import family
from report_findings import diff


def conditional(r):
    return f'{diff(r["delta_pp"])} [{fmt(r["conditional_lo"])} … {fmt(r["conditional_hi"])}]'


def blocks(data):
    overall,changes,parts=[],[],[]
    for d in data:
        name=family(d["mode"])
        assert d["libraries"]==50 and d["adaptations"]==600 and d["predictions"]==720000
        shift=d["growth_k20_minus_k100"]
        assert shift["after_z40"] and shift["nested"]
        changes.append([name]+[diff(r["overall"]["delta_pp"]) for r in sorted(d["results"],key=lambda x:x["k"])]+[conditional(shift),sum(x>0 for x in shift["per_task"].values())])
        lookup={r["k"]:r for r in d["results"]}
        for k,r in lookup.items():
            mean=r["overall"]
            overall.append([name,k,fmt(mean["grow"]),fmt(mean["static"]),
               conditional(dict(r,**mean)),str(r["positive_blocks"])+" / 5"])
        def values(i):
            return [fmt(i["grow"]),fmt(i["static"]),diff(i["delta_pp"])]
        rows=[]
        for idx,block in enumerate(lookup[100]["per_block"]):
            other=lookup[20]["per_block"][idx]
            assert block["tasks"]==other["tasks"]
            for task in block["tasks"]:
                row=[task+" · "+task_name(task)]
                for k in (100,20):
                    row+=values(lookup[k]["per_task"][task])
                rows.append(row+[diff(shift["per_task"][task])])
            rows.append(["Блок "+str(idx+1)]+values(block)+values(other)+[diff(shift["per_block"][idx])])
        parts.append('<details class="block-table"><summary>'+name+' · точность по десяти задачам и пяти блокам</summary>'+
           table(["Категория","Рост 100","База 100","Δ 100","Рост 20","База 20","Δ 20","Δ 20 − Δ 100"],rows)+
           '<p>В каждом блоке две получающие категории. Их средняя точность выделена цветом. Δ — разность между ростом и базой в п.п.</p></details>')
    return """
    <p>Дополнительная проверка переноса только внутри train CIFAR-100. В каждом из пяти блоков пару из c00–c09 полностью исключали из обучения и отбора. На восьми остальных категориях обучали новые библиотеки для каждой схемы и ветви. После заморозки отдельно адаптировали карту к каждой из двух исключённых задач. Для оценки отложили по 240 изображений каждого класса вне поддержек.</p>
    <p>Это 100 новых обучений и 1 200 адаптаций. Любые два блока имеют шесть общих доноров из восьми. Интервалы 95% условны для этих десяти задач и учитывают разброс по пяти инициализациям и трём поддержкам. Они не оценивают разброс по новым категориям.</p>
    """+table(["Схема","K","Рост, %","База, %","Δ, п.п. [95%]","Δ > 0 по блокам"],overall)+"""
    <p>В свободном DAG при K = 20 рост выиграл во всех пяти блоках. При K = 100 выигрыш сохранился в одном. Изменение эффекта между вложенными поддержками посчитали после просмотра z40, поэтому его следует проверять отдельно. Положительный сдвиг во всех 10 задачах DAG означает, что разность «рост минус база» при K = 20 больше той же разности при K = 100. Сам рост выиграл при K = 20 в восьми задачах из десяти. В основном тесте на c12–c19 такого устойчивого преимущества не было.</p>"""+table(
        ["Схема","Δ 20","Δ 100","Δ 20 − Δ 100, п.п. [95%]","Задач с положительным сдвигом из 10"],changes)+"".join(parts)



def selection(data):
    rows=[]
    for item in data:
        for r in item["results"]:
            for name in ("fold_grow","fold_static"):
                q=r["overall"][name]
                lo,hi=r["conditional95"][name+"_delta_pp"]
                rows.append([family(item["mode"]),r["k"],"Рост" if name=="fold_grow" else "База",
                             fmt(q["single"]),fmt(q["five"]),diff(q["delta_pp"])+f" [{fmt(lo)} … {fmt(hi)}]",
                             fmt(100*q["changed"],1),diff(q["delta_ms"])])
    return """
    <details><summary>Повторный отбор карты на пяти разбиениях поддержки</summary>
    <p>У тех же пар получателей оставили 32 исходных кандидата. Каждую карту оценили на пяти частях поддержки по очереди и затем снова подогнали голову на всех K. Воспроизведение исходного отбора 80/20 совпало на 38 400 оценках и 1 440 000 ответах. В колонке Δ сравниваются два способа отбора в одной ветви.</p>
    """+table(["Схема","K","Ветвь","80/20, %","Пять, %","Δ, п.п. [95%]","Смена карты, %","Δ, мс"],rows)+"""
    <p>Другой способ отбора часто менял победителя, но при этом требовал дополнительных вычислений. Все интервалы условны для десяти фиксированных задач.</p></details>"""


def limits(data):
    rows=[]
    changes=[]
    for item in data:
        for r in item["results"]:
            label=[family(item["mode"]),r["k"]]
            for count in ("8","16","32","64","128"):
                p=r["overall"]["prefixes"][count]
                g,b=p["fold_grow"],p["fold_static"]
                both=lambda k,m=1: fmt(g[k]*m)+" / "+fmt(b[k]*m)
                rows.append(label+[count,both("inner"),both("accuracy"),diff(p["growth_pp"]),
                                  both("changed",100),both("mac",1e-6)])
            delta=r["overall"]["change_128_minus_32_pp"]
            def interval(key):
                lo,hi=r["conditional95"][key]
                return f"{diff(delta[key])} [{fmt(lo)} … {fmt(hi)}]"
            changes.append(label+[interval(k) for k in ("fold_grow","fold_static","interaction")])
    return """
    <details><summary>Что изменилось при росте бюджета с 32 до 128 карт</summary>
    <p>Внутри каждого блока исходную последовательность карт продлили до 128. Для разных лимитов брали начало той же последовательности. Внутренняя оценка лидера на 20% поддержки растёт с числом вариантов. На независимых от поддержки изображениях изменения гораздо меньше. Первое число в каждой паре — рост, второе — база.</p>
    """+table(["Схема","K","Карт","Отбор, %","Проверка, %","Рост − база","Смена к 32, %","Млн MAC"],rows)+"""
    <p>Изменение проверочной точности при переходе от 32 к 128 картам, в п.п. Последняя колонка — изменение разности между ростом и базой.</p>
    """+table(["Схема","K","Рост [95%]","База [95%]","Сдвиг Δ [95%]"],changes)+"</details>"


def weights(data):
    rows=[]
    secondary=[]
    for d in data:
        assert d["controls"]==900 and d["random_tables"]==25
        for r in d["results"]:
            name=[family(d["mode"]),r["k"]]
            effects=r["overall"]["delta_pp"]
            acc=r["overall"]["accuracy"]
            def interval(key):
                lo,hi=r["conditional95"][key]
                return f"{diff(effects[key])} [{fmt(lo,3)} … {fmt(hi,3)}]"
            rows.append(name+[fmt(acc[k]) for k in ("GG","GR","GS","SG","SS")]+[interval("GG_GR"),interval("GG_SS")])
            secondary.append(name+[interval(k) for k in ("GG_GS","SG_SS","GG_SG","GS_SS","interaction")])
    return """
    <details><summary>Обмен таблицами и случайные направления весов</summary>
    <p>В каждой из 1 800 дополнительных адаптаций заново выбирали карту из 32 вариантов, после чего подгоняли голову. Первая буква — определения, вторая — таблица. G обозначает рост, S — базу. В R определения сохранены, а направления весов случайны при сохранённых смещениях и нормах строк. Это более узкое вмешательство, чем случайная библиотека в основном сравнении.</p>
    """+table(["Схема","K","GG, %","GR, %","GS, %","SG, %","SS, %","GG − GR","GG − SS"],rows)+"""
    <p>В трёх из четырёх срезов нижняя граница для обученных направлений против случайных оказалась положительной. Это не доказывает преимущество наращивания типов над базовыми. Например, в DAG при K = 100 направления помогают в сравнении с GR, а базовая SS точнее GG.</p>
    """+table(["Схема","K","GG − GS","SG − SS","GG − SG","GS − SS","Взаимодействие"],secondary)+"""
    <p>Две первые разности меняют веса при тех же определениях, две следующие меняют определения при той же таблице. Взаимодействие равно GG − GS − SG + SS. Все интервалы условные, без поправки за множество диагностик.</p></details>"""


def interval(summary,key):
    v=summary["overall"]["delta_pp"][key]
    lo,hi=summary["conditional95"][key]
    return f"{diff(v)} [{fmt(lo,3)} … {fmt(hi,3)}]"


def deep(data,coverage,replay,rtx):
    assert (rtx["maps"],rtx["predictions"],rtx["disagreements"])==(1200,1440000,0)
    assert (data["fits"],data["transfers"],data["predictions"])==(100,1200,1440000)
    assert sum(x["predictions"] for x in replay["groups"].values())==data["predictions"]
    assert sum(x["changed"] for x in replay["groups"].values())==len(replay["changed"])
    groups=("G2","S2","G4","S4")
    scores,detail,prices=[],[],[]
    for r in data["results"]:
        k=r["k"]
        effects=("G2_S2","G4_S4","G4_G2","S4_S2","interaction")
        scores.append([k]+[fmt(r["overall"]["accuracy"][name]) for name in groups]+
                      [interval(r,key) for key in effects])
        def add(title,row):
            detail.append([k,title]+[fmt(row["accuracy"][name]) for name in groups]+
                          [diff(row["delta_pp"][key]) for key in effects])
        for block in r["per_block"]:
            for task in block["tasks"]:
                add(task+" · "+task_name(task),r["per_task"][task])
            add("Блок "+str(block["block"]+1),block)
        for name in groups:
            group=name+"/K"+str(k)
            metrics=coverage[group]
            cost=metrics["cost_bits_per_task"]
            assert metrics["n"]==replay["groups"][group]["maps"]==150
            usage=[metrics["no_gen2_candidates"],metrics["no_gen2_winners"],metrics["with_last"],
                   " / ".join(map(str,metrics["calls_per_gen"][1:]))] if name.startswith("G") else ["—"]*4
            prices.append([k,name]+[fmt(cost[n],0) for n in ("1","16","100")]+usage)
    return """
    <h3>Два или четыре поколения в свободном DAG</h3>
    <p>Отдельная диагностика на тех же пяти блоках train. Условия зафиксированы до запусков, исправленный допуск ee9415a. Для каждой ветви заново обучили 25 библиотек. Генератор отличается от первой серии блоков. Пять фаз по 60 шагов, перезапуски AdamW и временной головы, а также последовательность пакетов совпадали у всех четырёх ветвей.</p>
    <p>В варианте G2 после шагов 60 и 240 отбирали по 4 типа из 16. В G4 отбирали по 2 из 8 после шагов 60, 120, 180 и 240. В обоих случаях приняли 8 типов из 32. Вместе с числом поколений изменились размер популяции и квота. S2 и S4 — парные контроли с базовыми типами.</p>
    """+table(["K","G2, %","S2, %","G4, %","S4, %","G2 − S2","G4 − S4","G4 − G2","S4 − S2","Сдвиг Δ"],
              scores)+"""
    <p>Главный контраст здесь — (G4 − S4) − (G2 − S2), в п.п. Интервалы условны для фиксированных задач. При K = 100 сдвиг равен +0,36 п.п. В самой растущей ветви разница составила всего +0,06 п.п., а в базовой −0,30 п.п. Оба интервала для главного контраста включают ноль.</p>
    <p>Генератор оставляет шанс 1/8 на карту с короткими блоками. В каждой растущей группе на 4 800 вариантов нашлось 597 без вызовов поколений 2 и выше. В одном из 150 поисков не оказалось ни одного такого варианта. Поэтому высокая доля победителей с новыми типами частично связана с распределением предложений.</p>
    <details class="block-table"><summary>Итоги по каждой задаче и каждому блоку</summary>
    """+table(["K","Задача","G2, %","S2, %","G4, %","S4, %","G2 − S2","G4 − S4","G4 − G2","S4 − S2","Сдвиг Δ"],detail)+"""
    </details><details><summary>Использование новых поколений и цена файла</summary>
    """+table(["K","Ветвь","N = 1","N = 16","N = 100","Без G2+ из 4 800","Без G2+ из 150","С последним","Вызовы G1 / G2 / G3 / G4"],prices)+f"""
    <p>Цена в битах на задачу по потокам NM4. Сумма вызовов учитывает вложенные обращения до тиражирования по 64 патчам. Сначала указано число проверявшихся карт без типов второго и последующих поколений, затем число таких победителей. «С последним» — победители с обращением к последнему поколению. Повтор на CPU дал {len(replay["changed"])} отличий от RTX на 1 440 000 ответов из 1 200 жёстких карт. В единственном расхождении на c01 обе версии ошиблись, разрыв между двумя оценками FP32 на CPU составил 1,79 × 10⁻⁷. Повторный вывод из NM4 на исходной RTX воспроизвёл все 1 440 000 ответов, включая спорный индекс 308 в z90/00215. Оба вывода RTX дали класс 0, CPU — класс 4, истинный класс 1. Число правильных ответов неизменно.</p></details>"""



def deadline(data):
    rows=[]
    details=[]
    for r in data:
        prefix=[family(r["mode"]),r["k"],fmt(r["limit_s"]*1000,2)]
        m=r["overall"]
        def effect(field):
            lo,hi=r["conditional95"][field]
            return f"{diff(m[field])} [{fmt(lo,3)} … {fmt(hi,3)}]"
        def both(field,scale=1):
            return " / ".join(fmt(scale*m[arm+"_"+field]) if m[arm+"_"+field] is not None else "—"
                            for arm in ("grow","static"))
        rows.append(prefix+[both("maps"),both("paired"),
                          effect("paired_delta_pp") if m["paired_delta_pp"] is not None else "—",
                          both("all"),effect("all_delta_pp")])
        details.append(prefix+[both("success",100),fmt(100*m["success_both"]),str(r["paired_repeats"])+" / 750",
                       r["missing_cells"],both("fit_ms"),both("overrun_ms"),both("refit_ms")])
    return """
    <h3>Общий лимит времени поиска</h3>
    <p>Только пять блоков внутри train. На поддержках откалибровали длительность проверки 32 карт. Для каждой схемы и K обеим ветвям назначили меньшую из двух медиан. Засчитывали только группы из восьми карт, полностью оценённые к сроку. Максимум — 64 карты. Повторная подгонка головы в квоту не входила.</p>
    """+table(["Схема","K","Лимит, мс","Допущено карт","Успели обе, %¹","Δ, п.п. [95%]","Все, %²","Δ все, п.п. [95%]"],rows)+"""
    <p><b>Обе ветви успели в 2 962 из 3 000 пар. Полностью потеряно 0 из 600 ячеек.</b> При K = 100 все пары успешны. При K = 20 в 17 повторах опоздала только ветвь с ростом (6 DAG и 11 SP), в 21 — только база (12 DAG и 9 SP). Совместных отказов не было. При замене отказов нулём эффект роста в DAG при K = 20 меняется с +0,53 до +0,83 п.п.</p>
    <p class="note">Первое число в парах — рост, второе — база. ¹ Условная точность учитывает только повторы, где каждая ветвь успела проверить хотя бы восемь карт. В каждой ячейке пять повторов с чередованием порядка запуска и одними и теми же картами. Все успешные пары усреднены внутри ячейки, затем с равными весами по ячейкам внутри задачи, задачам внутри блока и блокам. Ячейки без успешных пар подлежали исключению. ² В столбце «Все» учтены все пять повторов, отказ ветви даёт ей 0 из 1 200. Повторы используют одну поддержку и одни веса. Интервалы условны по задачам и донорам, пересэмплированы только seed и поддержки. Результат зависит от устройства и нагрузки.</p>
    <details><summary>Успешные запуски и фактическое время</summary>
    """+table(["Схема","K","Лимит, мс","Успех, %","Оба, %","Пар","Пропуски","Поиск, мс","Сверх, мс","Подгонка, мс"],details)+"""
    <p>Успех означает завершение первого пакета к сроку. Пропуск — ячейка, где не оказалось ни одной успешной пары. Таймер синхронизирован с CUDA. Поиск включает время последней группы, даже если она вышла за предел и её результат не использовался. Поэтому время запуска может превысить выделенную квоту.</p></details>"""



def readout(data):
    assert data["cells"]==1260 and data["base_replayed"]==1440000
    rows,changes,relative=[],[],[]
    readers={"base":"Квадранты","projected":"Адамар","full":"16 зон"}
    for group in data["groups"]:
        name=[family(group["mode"]),group["k"]]
        d=group["overall"]
        def delta(field,key):
            lo,hi=group["conditional95"][field][key]
            return f"{diff(d[field][key])} [{fmt(lo,3)} … {fmt(hi,3)}]"
        for key,label in readers.items():
            rows.append(name+[label]+[fmt(d[m][key]) for m in ("fold_grow","fold_static","flat_patch")]+
                        [delta("growth",key)])
            relative.append(name+[label,delta("grow_flat",key),delta("static_flat",key)])
            if key!="base":
                changes.append(name+[label]+[delta(f,key+"_minus_base")
                               for f in ("fold_grow","fold_static","flat_patch","growth")])
    return """
    <h3>Какая пространственная информация доходит до головы</h3>
    <p>После проверки перестановок патчей сравнили три способа чтения. В каждом из пяти блоков заново выбрали карту для каждого чтения из одного и того же списка 32 кандидатов. Квадранты воспроизвели исходные 1 440 000 ответов. Плоский контроль <code>flat_patch</code> использует те же операции на 48 исходных значениях каждого патча без поиска карты. Это отличается от <code>head_only</code>, где внутри каждого патча отдельно усредняются 16 пикселей каждого канала.</p>
    <div class="readout-gallery">
      <div><div class="pool-demo" aria-hidden="true"><span>+ +<br>+ +</span></div>
      <b>Квадранты · 192</b><p>Среднее 16 патчей в каждом квадранте. Один выход даёт одно число на квадрант.</p></div>
      <div><div class="pool-demo had" aria-hidden="true"><span>+ −<br>+ −</span></div>
      <b>Адамар · 192</b><p>Четыре локальных средних дают одну фиксированную проекцию. Номер строки равен сумме номера выхода и квадранта по модулю 4. Строки (++ ++), (+− +−), (++ −−), (+− −+) делят на два. Показана вторая.</p></div>
      <div><div class="pool-demo fine" aria-hidden="true"><span>a b<br>c d</span></div>
      <b>16 зон · 768</b><p>Отдельное среднее на каждые 2 × 2 патча. Сохраняются все четыре числа в каждом квадранте.</p></div>
    </div>
    <p>В первом и втором вариантах голова FP32 занимает 30 880 бит, в третьем — 123 040 бит. В расчёте учтены пять смещений. Для обозначения одного из трёх способов можно использовать ещё 2 бита. Это оценка полей до сжатия, отдельно от таблиц реальных файлов NM4.</p>
    """+table(["Схема","K","Чтение","Рост, %","База, %","Плоский, %","Рост − база [95%]"],rows)+"""
    <p>При K=20 переход к 16 зонам поднял точность SP с ростом с 36,35 до 38,73%. У базы она тоже выросла, с 36,40 до 38,37%. При K=100 тот же переход ухудшил обе ветви SP. У DAG с ростом изменения в обе стороны составили менее 0,4 п.п. Для всех трёх способов чтения плоского контроля независимый расчёт на CPU в FP64 повторил 216 000 из 216 000 прогнозов RTX.</p>
    <details><summary>Изменение от чтения и сравнение с плоскими признаками</summary>
    <p>В первой таблице показан эффект смены квадрантов на альтернативное чтение в п.п. Справа — сдвиг разности между ростом и базой. Плоский контроль одинаков для SP и DAG, его интервалы учитывают только три поддержки.</p>
    """+table(["Схема","K","Чтение","Рост","База","Плоский","Сдвиг Δ"],changes)+"""
    <p>Сравнение с плоским контролем при одном чтении отражает одновременно нелинейность и выбор карты. Для режима 16 зон к этому добавляется четырёхкратное увеличение числа входов в классификатор относительно стандартной головы.</p>
    """+table(["Схема","K","Чтение","Рост − плоский","База − плоский"],relative)+"</details>"



def duration(data):
    accuracy,changes,sources,detail=[],[],[],[]
    for mode in data:
        label=family(mode["mode"])
        for steps in ("20","100","500"):
            pricing=mode["source"][steps]
            prefix=mode["prefix_matches_of_75"].get(steps)
            sources.append([label,steps,pricing["steps"],fmt(pricing["grow_s"]),fmt(pricing["static_s"]),
                            pricing["definitions_equal_to_100"],"—" if prefix is None else f"{prefix} / 75"])
        for r in mode["results"]:
            def effect(k):
                value=r["overall"]["change_pp"][k]
                lo,hi=r["conditional95"][k]
                return f"{diff(value)} [{fmt(lo,3)} … {fmt(hi,3)}]"
            for length in ("20","100","500"):
                score=r["overall"]["accuracy"][length]
                accuracy.append([label,r["k"],length,fmt(score["grow"]),fmt(score["static"]),diff(score["growth_pp"])])
            for length in ("500","20"):
                changes.append([label,r["k"],length+" − 100"]+[effect(field+"_"+length+"_minus_100")
                                for field in ("grow","static","growth_pp")])
            for block in r["per_block"]:
                def part(name,z):
                    detail.append([label,r["k"],name]+[diff(z["accuracy"][i]["growth_pp"]) for i in ("20","100","500")]+
                                  [diff(z["change_pp"]["growth_pp_500_minus_100"])])
                for task in block["tasks"]:
                    part(task+" · "+task_name(task),r["per_task"][task])
                part("Блок "+str(block["block"]+1),block)
    return """
    <details><summary>Если увеличить длительность обучения словаря в пять раз</summary>
    <p>На тех же пяти блоках сравнили три длины фазы L = 20, 100 и 500 шагов. Каждая библиотека проходила три фазы. Обучение начиналось с исходной инициализации. На исключённых задачах во всех случаях заново проверяли 32 карты. Число K относится к размеру поддержки получателя. При L = 100 повторили 100 обучений и 1 200 адаптаций. Все 1 440 000 прогнозов совпали. В расчёты при L = 100 входят только исходные результаты.</p>
    """+table(["Схема","K","Шагов в фазе","Рост, %","База, %","Δ, п.п."],accuracy)+"""
    <p>Главная оценка этой диагностики — сдвиг эффекта роста в DAG при увеличении L со 100 до 500. При K = 100 сдвиг составил +0,276 п.п. [−0,185 … +0,807]. Точность растущей ветви изменилась всего на +0,036 п.п. При K = 20 сдвиг имеет противоположный знак, −0,568 п.п. [−1,020 … −0,002]. Верхняя граница близка к нулю. Интервалы условны для десяти задач, без поправки на множество диагностик. В таблице изменения точности относительно L = 100 в каждой ветви и разность этих изменений в п.п.</p>
    """+table(["Схема","K","L","Рост [95%]","База [95%]","Сдвиг Δ [95%]"],changes)+"""
    <p>Стоимость обучения для 25 словарей на ветвь в секундах. Отдельно проверены совпадения определений с L = 100 и потоков индексов с началом каждой длинной фазы на L = 500.</p>
    """+table(["Схема","L","Шагов всего","Рост, с","База, с","Определения","Потоки"],sources)+"""
    <details class="block-table"><summary>Эффект роста по категориям и блокам, п.п.</summary>
    """+table(["Схема","K","Задача","L = 20","L = 100","L = 500","500 − 100"],detail)+"</details></details>"



def shifted(data):
    assert data["cells"]==1260 and data["base_replayed"]==1512000 and data["predictions"]==3024000
    effects,absolute,detail,prices=[],[],[],[]
    arms={"fold_grow":"Рост","fold_static":"База","flat_patch":"Плоский"}
    for g in data["groups"]:
        name=[family(g["mode"]),g["k"]]
        def estimate(field,key):
            lo,hi=g["conditional95"][field][key]
            return f'{diff(g["overall"][field][key])} [{fmt(lo)} … {fmt(hi)}]'
        effects.append(name+[estimate(field,"shift_minus_base") for field in (*arms,"growth")])
        for key,label in (("base","Одна"),("shift","Четыре")):
            absolute.append(name+[label]+[fmt(g["overall"][arm][key]) for arm in arms]+
                            [estimate(field,key) for field in ("growth","grow_flat","static_flat")])
        def part(label,d):
            detail.append(name+[label]+[diff(d[field]["shift_minus_base"]) for field in (*arms,"growth")])
        for block in g["per_block"]:
            for task in block["tasks"]:
                part(task+" · "+task_name(task),g["per_task"][task])
            part("Блок "+str(block["block"]+1),block)
    for r in data["mean_costs"]:
        def stages(field):
            return " / ".join(fmt(r[field][key]/1e6,2) for key in ("search","refit","eval"))
        prices.append(["RGB" if r["mode"]=="flat" else family(r["mode"]),arms[r["method"]],r["k"],
                       1 if r["view"]=="base" else 4]+[fmt(r[key]*1000,3) for key in ("fit_s","refit_s","eval_s")]+
                      [stages("structural_mac"),stages("dense_mac")])
    return """
    <h3>Что меняет сдвиг границ патчей</h3>
    <p>В пяти блоках CIFAR-100 train сравнили одну сетку с четырьмя положениями. Кроме исходного изображения брали три циклических сдвига на два пикселя вправо, вниз и по диагонали. Все пиксели сохранены, но на стыках возникают искусственные соседства. Четыре вектора из 192 признаков усредняли до стандартизации и подгонки головы на поддержке. То же правило применили к запросам. Поиск повторяли среди тех же 32 карт. Плоский контроль работает без поиска. Все 1 512 000 ответов при одном положении совпали с прежними журналами.</p>
    <p><b>Четыре положения повысили среднюю точность во всех ветвях.</b> У SP при K = 100 рост и база прибавили по четыре п.п. У DAG преимущество роста над базой изменилось на +0,70 п.п. при K = 100 и на −0,46 п.п. при K = 20. При каждом K знак изменения в DAG совпал во всех пяти блоках, хотя любые два блока делят шесть доноров. Польза от сдвига видна и без библиотеки. Среднее время вывода графов на 1 200 запросах выросло в 2,91–3,36 раза. Эти результаты получены после просмотра других диагностик и не проверены на официальном тесте.</p>
    """+table(["Схема","K","Рост, п.п.","База, п.п.","Плоский, п.п.","Сдвиг Δ, п.п."],effects)+"""
    <p class="note">Сдвиг Δ показывает, насколько изменилась разность рост минус база. 95% интервалы условны для десяти фиксированных задач. У плоского контроля перевыбирали только поддержки.</p>
    <details><summary>Точность, разрывы с плоской моделью и парные изменения по задачам</summary>
    """+table(["Схема","K","Сеток","Рост, %","База, %","Плоский, %","Δ, п.п.","Рост − плоский","База − плоский"],absolute)+"""
    <p>Изменение при переходе с одной сетки на четыре, п.п.</p>
    """+table(["Схема","K","Задача","Рост","База","Плоский","Сдвиг Δ"],detail)+"""
    </details><details><summary>Цена четырёх извлечений признаков</summary>
    <p>Среднее на одну адаптацию. В каждой тройке последовательно указаны поиск, повторная подгонка головы и вывод на 1 200 запросах. MAC учитывают скалярные связи либо фактические размеры плотных операций. Сдвиги, усреднение и перемещение данных в MAC не входят. При четырёх положениях число подгонок головы сохраняется.</p>
    """+table(["Схема","Ветвь","K","Сеток","Поиск, мс","Подгонка, мс","Вывод, мс","Граф, млн MAC","Плотные, млн MAC"],prices)+"</details>"
