"""Account for actual optimizer steps rather than the number of task-level log lines."""
from collections import defaultdict
from statistics import median
from html import escape
from report_base import KEYS,LABEL,number,table


def jobs(rows):
    seen={}
    for row in rows:
        key=row["config"]["id"]
        prior=seen.setdefault(key,row)
        if any(prior[k]!=row[k] for k in ("batch_tasks","train_s","steps","eval_s")):
            raise ValueError("Inconsistent job timing "+key)
    return list(seen.values())


def queue_section(summaries):
    planned=("main","controls","common_init","equal1","equal16","domains","domain_controls",
             "secondary","splits","more_controls","wide","capacity")
    completed=[k for k in planned if k in summaries]
    actual=sum(summaries[k]["steps"] for k in completed)
    body=[]
    for name,s in summaries.items():
        body.append([escape(name),s["jobs"],number(s["steps"],0),number(s["task_steps"],0),
                     number(s["train_s"],1),number(s["elapsed"],1),
                     number(s["util"],2) if s.get("util") is not None else "—",
                     number(100*s["coverage"]) if s.get("coverage") is not None else "—"])
    steps=sum(s["steps"] for s in summaries.values())
    elapsed=sum(s["elapsed"] for s in summaries.values())
    tbl=table(["Очередь","Запусков","Шагов","Шагов × задач","Обучение, с","Всего, с","GPU, %","Охват, %"],body)
    return f'''<details><summary>Очереди RTX · {number(steps,0)} обновлений за {number(elapsed/60,1)} мин</summary>
    <p>План заморозки предусматривал 2 258 000 обновлений в 12 очередях. Фактически в {len(completed)} завершённых очередях этого плана зарегистрировано {number(actual,0)} обновлений. Ещё {number(steps-actual,0)} относятся к остальным строкам таблицы. Счётчик включает только очереди с переданным итоговым журналом.</p>
    <div class="paper">{tbl}</div>
    <p>Сумма для перечисленных завершённых очередей. Один шаг Adam одновременно обновляет несколько карт. Монитор опрашивал nvidia-smi примерно каждые три секунды. Средняя загрузка GPU взвешена по времени наблюдений. Охват показывает долю времени сеансов с доступными измерениями. Пропущенные отсчёты не заполнялись. Время очереди включает ввод, контрольные прогнозы и запись журналов. Время работы всей команды может отличаться.</p></details>'''


def profile_section(profile):
    parts=[]
    acceleration=[]
    for k in KEYS:
        d=profile[k]
        parts.append([LABEL[k],*[number(d["components_ms"][name],3) for name in
                                ("matrices","forward_ce","backward","adam")]])
        values=[]
        for b in ["batch1","batch32","batch256"]:
            values.extend(number(d[b][key],3) for key in ("eager_ms","replay_ms"))
        acceleration.append([LABEL[k],*values])
    stages=table(["Метод","Сборка","Проход и CE","Градиенты","Adam"],parts)
    speed=table(["Метод","B1","Граф","B32","Граф","B256","Граф"],acceleration)
    return f'''<details><summary>Профиль на validation · W64 L8 M32</summary>
    <p>Миллисекунды на шаг. Из 60 интервалов CUDA Events первые 10 исключены. Интервалы потока могут включать паузы ожидания CPU. CE — перекрёстная энтропия.</p>
    <div class="duo"><div class="paper">{stages}</div><div class="paper">{speed}</div></div>
    <p>Правая таблица сравнивает обычный вызов с повтором CUDA Graph для собранного инференса в мс. Логиты совпали. Объединение пяти выборок для обучения ускорило вычисления, но изменило часть решений иерархических вариантов. Для подтверждения сохранено исходное пакетирование.</p></details>'''


def timing_section(main,controls=(),summaries=None,profile=None):
    src=defaultdict(list)
    adapt=defaultdict(list)
    for r in jobs(main):
        if r["config"].get("pretrain"):src[r["method"]].append(r)
        elif r["shot"]==20:adapt[r["method"]].append(r)
    body=[]
    for k in KEYS:
        source,transfer=src[k],adapt[k]
        def summarize(group,field):
            return number(median(r[field] for r in group),3) if group else "—"
        body.append([LABEL[k],summarize(source,"train_s"),summarize(transfer,"train_s"),
                     number(max(r["peak_mb"] for r in transfer),1),
                     number(max(r["peak_mb"]-r["allocated_mb"] for r in transfer),1),
                     number(max(r["stats"]["compiled_err"] for r in transfer),7)])
    fit=table(["Вариант","Банк, с","Адаптация, с","Пик, МБ","Прирост, МБ","Макс. |Δ логит|"],body)
    from report_evidence import CONTROLS
    ctrl=defaultdict(list)
    for row in jobs(controls):
        if row["config"]["family"]=="control":
            ctrl[row["method"]].append(row)
    ctrl_rows=[]
    for method,label in CONTROLS.items():
        group=ctrl[method]
        if not group:continue
        ctrl_rows.append([label,len(group),group[0]["batch_tasks"],summarize(group,"train_s"),
                          summarize(group,"peak_mb"),number(max(r["peak_mb"] for r in group),2)])
    ctrl_grid=table(["Метод","Запуски","Задач","Адаптация, с","Медиана пика, МБ","Макс., МБ"],ctrl_rows)
    ctrl_panel=f"""<details><summary>Адаптация контролей</summary>
    <div class="paper">{ctrl_grid}</div>
    <p>Время — медиана на запуск, измеряется для всех одновременно адаптируемых задач. У варианта с нуля для каждой категории создаётся отдельная библиотека, поэтому он обучается по одной задаче за запуск.</p></details>""" if ctrl_rows else ""
    timing=[]
    labels={**LABEL,"free":"Свободные","scratch":"С нуля","random_bank":"Случайный банк"}
    for r in jobs([*main,*controls]):
        stats=r["stats"]
        if not all(b in stats for b in ("1","32","256")) or r["shot"]!=20:continue
        cells=[]
        for b in ("assembly","1","32","256"):
            if b not in stats:
                cells.append("—")
                continue
            v=stats[b]
            cells.append(number(median(v["ms"]),3)+" / "+number(v["peak_bytes"]/1024,1))
        name=labels.get(r["method"],CONTROLS.get(r["method"],r["method"]))
        if r["batch_tasks"]==1:name+=f' · {r["task"]}'
        timing.append([name,r["batch_tasks"],
                       number(stats["mac"],0),number(stats.get("dense_mac",stats["mac"]),0),*cells])
    table_time=table(["Метод","Задач","MAC","Плотный MAC","Сборка","B1","B32","B256"],timing)
    return f'''<section id="runtime"><div class="eyebrow">RTX 5070 Ti · PyTorch 2.11.0+cu128</div>
    <h2>Цена обучения и исполнения</h2>
    <p>Медиана времени на запуск. Исходный банк учится одновременно на 12 задачах. Адаптация при 20 метках на класс идёт сразу на четырёх. Пик выделенной памяти и его прирост от начала цикла приведены для самого затратного случая. Проверка декодирования сравнивает логиты до и после сборки.</p>
    <div class="paper">{fit}</div>{ctrl_panel}
    <h3>Статический граф на GPU</h3>
    <p>В последних четырёх столбцах указаны миллисекунды на пакет и прирост пика в КиБ. B — число изображений на каждую задачу. Сборка проводится отдельно, при инференсе вход уже подготовлен. Использовано 10 прогревов и пять блоков по 40 вызовов, для сборки по 20. Показана медиана пяти замеров с синхронизацией CUDA.</p>
    <div class="paper">{table_time}</div>
    <p class="caption">На изображение в дискретной сети приходится 8LW + WC MAC. Плотная реализация тратит 4LW² + WC MAC, включая нулевые позиции. Из экономии бит в хранилище нельзя напрямую вывести задержку.</p>
    {profile_section(profile) if profile else ""}{queue_section(summaries) if summaries else ""}</section>'''


def frozen_ledger(d,summaries):
    total=d["total"]
    repeat=d["repeated"]
    if len(d["queues"])!=12:raise ValueError("Incomplete ledger")
    for key,entry in d["queues"].items():
        for field in ("jobs","records","steps","task_steps"):
            if entry[field]!=summaries[key][field]:
                raise ValueError(f"Ledger mismatch {key} {field}")
    for name,value in total.items():
        if sum(v[name] for v in d["queues"].values())!=value:
            raise ValueError("Ledger total mismatch "+name)
    for name,value in repeat.items():
        if sum(v.get(name,0) for v in d["repeats_by_first_queue"].values())!=value:
            raise ValueError("Count mismatch "+name)
    body=[]
    for key,title in [("source","Обучение библиотек"),("adapt","Адаптация карт")]:
        if repeat[key+"_identical_jobs"]!=repeat[key+"_jobs"]:raise ValueError("Repeat mismatch")
        body.append([title,*[number(total[key+"_"+q],0) for q in ("jobs","rows","steps")],
                     number(repeat[key+"_jobs"],0),number(repeat[key+"_steps"],0)])
    body.append(["Всего",*[number(total[k],0) for k in ("jobs","records","steps")],
                 *[number(repeat["source_"+k]+repeat["adapt_"+k],0) for k in ("jobs","steps")]])
    grid=table(["Этап","Запусков","Строк задач","Шагов","Повторов","Шагов в повторах"],body)
    return f'''<h3>Замороженные 12 очередей</h3>
    <div class="paper">{grid}</div>
    <p>Фактически выполнено {number(total["steps"],0)} обновлений из запланированных 2 258 000. За один шаг оптимизатор может обновлять сразу несколько карт. Если учитывать каждую задачу отдельно, получается {number(total["task_steps"],0)} обновлений задач.</p>
    <p>Внутри очередей дубликатов ключей {sum(v["duplicate_keys"] for v in d["queues"].values())}. Между очередями повторялись обучение библиотек и адаптация варианта 4 в контроле с общим банком. Результаты этих повторов совпали. Повторные вычисления входят в фактический расход, а при оценке основного эффекта используются только строки основной серии.</p>
    <p class="caption">Всего после адаптации сохранено {number(total["predictions"],0)} ответов с повторным использованием изображений, включая {number(repeat["predictions"],0)} ответов в дублирующихся запусках. Число ответов не равно числу независимых наблюдений. Разработка до заморозки и последующие дополнительные серии в таблицу не входят.</p>'''


def kernel_panel(d):
    rows=[]
    for key,item in d["timings"].items():
        method,t=key.split("_")
        for batch,z in item["batches"].items():
            rows.append([method.upper(),t,batch,*[number(z[k]["median_us"]) for k in
                        ("eager","graph","sparse","packed")]])
    grid=table(["Карта","Задач","Пакет","Плотный","Граф CUDA","Разреженный","NM3"],rows)
    one=d["timings"]["hl_1"]
    t=one["batches"]["1"]
    compact=d["packed"]
    sparse=d["sparse"]
    headline=table(["Исполнение HL","Данные модели, Б","Медиана, мкс","Мин.","Макс."],
      [[label,number(one["bytes"][size],0),*[number(t[method][k+"_us"]) for k in ("median","min","max")]]
        for label,size,method in [("Плотное","dense","eager"),("Плотное · граф CUDA","dense","graph"),
                                  ("Разреженное","sparse","sparse"),("Из битов NM3","packed","packed")]])
    return f"""<h3>Исполнение прямо из битов NM3 на RTX 5070 Ti</h3>
    <p>Одна карта HL и одно подготовленное изображение на GPU. Для каждого блока из 40 вызовов с синхронизацией на границах время блока делили на 40. Медиана пяти таких средних при чтении NM3 без разворачивания плотных матриц составила {number(t["packed"]["median_us"])} мкс. Подготовленный разреженный граф быстрее, но хранит больше данных на устройстве.</p>
    <div class="paper">{headline}</div>
    <p>На всех четырёх вариантах из 1600 основных карт при чтении NM3 изменилось {compact["changed"]} из {number(compact["n"],0)} ответов, при разреженном исполнении {sparse["changed"]} из {number(sparse["n"],0)}. Максимальные абсолютные расхождения логитов с плотным исполнением составили {number(compact["max_abs"],7)} и {number(sparse["max_abs"],7)} соответственно.</p>
    <details><summary>Все размеры пакетов и замеры четырёх вариантов</summary>
    <p>Среднее время вызова внутри блока в микросекундах. Данные уже на GPU. Вход и выход разреженного и упакованного вариантов выделены заранее. Время передачи, усреднения пикселей и компиляции исключено. Показаны медианы пяти серий по 40 вызовов после десяти прогревов с синхронизацией между сериями. Размеры в верхней таблице учитывают представление модели без рабочих буферов. Измерения относятся к этим реализациям на одной видеокарте.</p>
    <div class="paper">{grid}</div></details>"""


def latency_panel(path):
    import json, gzip
    with gzip.open(path) as file:
        d=json.load(file)
    n=d["count"]
    fast=path.name=="latency-head.json.gz"
    methods=("packed","linear","sparse","head_graph","head","graph","eager") if fast else ("packed","head","sparse","graph","eager")
    headers=["HL NM3","Прямая · ядро","HL разреж.","Прямая · Graph","Прямая · bmm","HL Graph","HL eager"] if fast else ["HL NM3","Голова FP32","HL разреж.","HL Graph","HL eager"]
    title="Специализированные ядра HL и прямой FP32-головы" if fast else "Синхронная задержка HL и прямой головы"
    rows=[]
    if n!=100 or len(d["measurements"])!=32:
        raise ValueError("Incomplete latency measurements")
    for t in (1,4):
        for b in (1,32,256,500):
            rec=d["measurements"][f"hl/{t}/{b}"]
            for mode,label in (("resident","GPU"),("pixels","Пиксели")):
                row=[f"{t} × {b}",label]
                for method in methods:
                    key=f"{method}/{mode}"
                    samples=sorted(rec["samples_us"][key])
                    if len(samples)!=n or rec["median_us"][key]!=median(samples) or rec["p95_us"][key]!=samples[94]:
                        raise ValueError("Latency summary mismatch")
                    row.append(number(median(samples))+" / "+number(samples[94]))
                rows.append(row)
    grid=table(["Задач × B","Путь",*headers],rows)
    extra="Для сравнения отдельных ядер используйте первые два столбца времени одной серии. Прямая голова исполняется одним ядром, также показаны её варианты CUDA Graph и bmm." if fast else "Голова использует PyTorch bmm и отдельное прибавление смещения."
    verification=""
    if fast:
        checks=d["linear_check"]
        if len(checks)!=400:raise ValueError("Missing specialized head replay")
        changes=sum(x["changed"] for x in checks.values())
        max_diff=max(x["max_abs"] for x in checks.values())
        verification=f"<p>В одном перемешанном прогоне с одной картой и одним изображением на GPU прямая голова быстрее HL. При включении пути от пикселей до меток разница медиан меньше микросекунды. Замеры относятся к этой реализации и устройству.</p><p>Специализированную голову до замеров сопоставили со штатным выводом RTX на 400 картах с проверенными хешами. Изменений класса {changes} из 200 000, максимальное абсолютное отклонение логита {max_diff:.3g}.</p>"
    return f"""<details><summary>{title} · медиана и p95</summary>
    <p>Микросекунды за один вызов, медиана / 95-й процентиль. На {escape(d["device"])} измеряли каждый режим {n} раз после 10 прогревов, синхронизируя каждый вызов и перемешивая порядок. Взяты первые B изображений одной или четырёх задач, seed 200, поддержка 0. Голова FP32 читает тот же вход 8×8 напрямую.</p>
    <div class="paper">{grid}</div>
    {verification}<p>«GPU» начинается с подготовленного входа на устройстве и заканчивается логитами. «Пиксели» включает копирование исходных изображений из закреплённой памяти CPU, усреднение и нормирование, копирование входа в общий буфер GPU, вывод, выбор класса и возврат меток uint8 в закреплённую память CPU. {extra} Сопоставляются конкретные реализации. Загрузка файлов, подготовка модели и захват графа не входят. Средние по блокам в соседней таблице измерены другим способом.</p></details>"""


def cpu_ledger(d):
    total=d["total"]
    groups=d["groups"]
    for key in ("runs","updates","task_updates"):
        if sum(g[key] for g in groups.values())!=total[key]:
            raise ValueError("CPU ledger mismatch")
    rows=[[escape(k),number(g["runs"],0),number(g["updates"],0),number(g["task_updates"],0),number(g["seconds"],1)]
          for k,g in groups.items()]
    grid=table(["Серия","Групп","Шагов","Шагов × задач","Секунд"],rows)
    return f"""<details><summary>Проверки механизма на CPU · {number(total['updates'],0)} подтверждённых шагов</summary>
    <p>Учтены завершённые группы из cpu-extra-ledger.json. Один шаг может обновить несколько задач, поэтому при подсчёте по задачам выходит {number(total['task_updates'],0)}. Эти величины описывают одну работу. В первую строку входят ранние серии, включая L3.</p>
    <div class="paper">{grid}</div>
    <p>Циклы обучения частично шли параллельно. Их длительности нельзя складывать для оценки времени проекта. При прерываниях в 23:12 и 23:41 UTC могли потеряться ещё 0–400 и 0–200 шагов соответственно, суммарно 0–600. Более ранняя потеря в 21:51 в этот диапазон не входит, её объём неизвестен. Показаны только серии механизма. Отдельные аудиты, повторные проверки экспорта и обучение на RTX сюда не входят.</p></details>"""


def operator_ledger(d,summaries,audit):
    queues=d["queues"]
    if audit["including_reported_p0"]!=d["known_minimum"] or set(queues)!=set(audit["by_queue"]):
        raise ValueError("Independent ledger mismatch")
    for name,row in queues.items():
        other=audit["by_queue"][name]
        for k in ("steps","task_steps","train_s","elapsed_s","groups","rows","source_steps"):
            alias={"groups":"jobs","source_steps":"source"}.get(k,k)
            if abs(row[k]-other[alias])>1e-6:raise ValueError(f"Independent audit {name} {k}")
        if name.startswith("pilot/"):
            summaries[name]=dict(jobs=row["groups"],records=row["rows"],steps=row["steps"],
                                 task_steps=row["task_steps"],train_s=row["train_s"],elapsed=row["elapsed_s"],
                                 util=row["mean_util"])
        for a,b in (("jobs","groups"),("records","rows"),("steps","steps"),("task_steps","task_steps")):
            if summaries[name][a]!=row[b]:raise ValueError(f"Queue totals {name} {a}")
    if set(summaries)!=set(queues):raise ValueError("Unexpected queues")
    rows=[]
    keys=("groups","rows","steps","task_steps")
    for name,title in (("pilot_validation","Пилоты и подбор"),("frozen","Подтверждение"),("extensions","Дополнительные серии")):
        rec=d["sections"][name]
        if any(rec[k]!=sum(queues[q][k] for q in rec["names"]) for k in keys):
            raise ValueError("Section ledger mismatch")
        rows.append([title,len(rec["names"]),*[number(rec[k],0) for k in keys]])
    total=d["total"]
    if any(total[k]!=sum(r[k] for r in queues.values()) for k in keys):raise ValueError("Total ledger mismatch")
    rows.append(["Всего по очередям",len(queues),*[number(total[k],0) for k in keys]])
    grid=table(["Этап","Очередей","Групп","Строк","Шагов","Шагов × задач"],rows)
    lower=d["known_minimum"]
    extra=d["extra_work"]
    for k in ("steps","task_steps"):
        if total[k]+sum(x[k] for x in extra.values())!=lower[k]:raise ValueError("Technical repeats")
    tech=lower["steps"]-total["steps"]
    return f"""<h3>Полный учёт работы RTX</h3>
    <p>По журналам и записи оператора выполнено не менее <strong>{number(lower['steps'],0)} шагов</strong> оптимизатора на GPU. При отдельном подсчёте по задачам это {number(lower['task_steps'],0)} обновлений. Оба числа описывают одну работу.</p>
    <div class="paper">{grid}</div>
    <p>В 27 очередях на обучение библиотек пришлось 1 036 000 шагов, на адаптацию 2 854 680. В первых девяти очередях 607 080 шагов подбора и 22 600 шагов пилотов и коротких проверок. Сверх очередей учтено ещё {number(tech,0)} шагов. Из них 6 640 на профилирование, 600 на прерванный пилот, 600 на сравнение устройств, 800 на проверку общего старта и 20 000 на повторное обучение прямых голов. Без 600 шагов прерванного пилота p0, известных только из записи оператора, сумма равна 3 918 720. В прерванной группе val3 сверх счётчика могли пройти ещё 0–200 шагов. Время вывода и работа CPU в шаги RTX не входят.</p>"""


def telemetry_panel(d,ledger,summaries):
    if d["max_interval_s"]!=6 or set(d["queues"])!=set(summaries):
        raise ValueError("Unexpected monitoring scope")
    rows=[]
    for key,name in (("all","Все очереди"),("frozen","Замороженные"),("pilot_validation","Пилоты и подбор"),
                     ("extensions","Дополнительные")):
        rec=d["all"] if key=="all" else d["sections"][key]
        names=tuple(summaries) if key=="all" else ledger["sections"][key]["names"]
        items=[d["queues"][q] for q in names]
        observed=sum(q["observed_s"] for q in items)
        elapsed=sum(q["elapsed_s"] for q in items)
        load=sum(q["observed_s"]*q["observed_util_percent"] for q in items)
        metrics=dict(observed_s=observed,elapsed_s=elapsed,coverage=observed/elapsed,
                     observed_util_percent=load/observed,missing_zero_util_percent=load/elapsed,
                     missing_full_util_percent=(load+100*(elapsed-observed))/elapsed)
        if any(abs(v-rec[k])>1e-6 for k,v in metrics.items()):raise ValueError("Inconsistent monitoring summary")
        rows.append([name,len(items),number(observed),number(elapsed),number(100*rec["coverage"]),
                     number(rec["observed_util_percent"]),number(rec["missing_zero_util_percent"]),
                     number(rec["missing_full_util_percent"])])
    for key,rec in d["queues"].items():
        summaries[key].update(util=rec["observed_util_percent"],coverage=rec["coverage"])
    grid=table(["Этап","Очередей","Наблюдали, с","Сеансы, с","Охват, %","Загрузка, %","Если 0%","Если 100%"],rows)
    return f"""<h3>Сколько времени GPU был занят</h3>
    <div class="paper">{grid}</div>
    <p>Загрузка по nvidia-smi для всей видеокарты, включая графический рабочий стол. Для соседних отсчётов в одном сеансе с интервалом до 6 секунд взяли среднее двух значений с весом по длительности. Промежутки длиннее 6 секунд и края без замеров исключены из наблюдаемого времени. Для controls объединили данные без двойного учёта. В этой очереди был разрыв 146,79 с.</p>
    <p>Последние столбцы показывают, какой была бы средняя загрузка за все сеансы, если в каждую пропущенную секунду загрузка составляла 0% либо 100%. Это границы чувствительности к пропускам. Время между сеансами не входит в расчёт.</p>"""
