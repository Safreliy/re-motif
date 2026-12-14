"""Detail panels for the independent depth series and diagnostic replays."""
from collections import Counter
from report_base import KEYS,LABEL,number,percent,table,signed
from report_results import ci
from export_replay import read


def depth_section(folder):
    d=read(folder/"summary.json")
    types=read(folder/"types.json")
    replay=read(folder/"replay.json")
    body=[]
    for name,r in d["results"].items():
        bits=r["bits"]["total"]
        body.append([name.replace("-mixed"," · смесь"),number(r["acc"]),percent(r["narrow"]),
                     number(r["mac"],0),*[number(bits[str(t)]/t,1) for t in (1,16,100)]])
    grid=table(["Уровень","Точность, %","Узких","MAC","N=1","N=16","N=100"],body)
    contrasts=table(["Контраст","Δ, п.п.","95% ДИ","С поправкой"],
                    [[k.replace(" vs "," − ").replace("-mixed"," см."),signed(v["mean"]),ci(v),ci(v,True)]
                     for k,v in d["contrasts"].items()])
    live=types["L3"]
    example=live["example"]
    matrices=[]
    for part in example["parts"]:
        for stage,key in enumerate(["A","B"]):
            for out,row in enumerate(part["rows"][stage]):
                matrices.append([f'#{part["l2"]}',key,out,row,*[number(a,4) for a in part[key][out]]])
    scalar=table(["L2","Стадия","Выход","Строка L0","Вес 0","Вес 1"],matrices)
    calls=Counter((p["task"],p["block"]) for p in example["placements"])
    repeats=table(["Категория","Слой 1","Слой 2"],[[t,calls[t,0],calls[t,1]] for t in range(16,20)])
    v=d["contrasts"]["L3 vs L2"]
    return f'''<section id="depth"><div class="eyebrow">Отдельная CPU-серия · CIFAR-100</div>
    <h2>Помогает ли ещё один уровень?</h2>
    <p>В двух блоках по четыре стадии L1. Уровень L2 выбирает две независимые ссылки на макросы, L3 хранит их упорядоченную пару под одним адресом. Для смешанной формы можно заменить внутренний узел 2→2→2 на 2→1→2. Ширина остаётся 64, но здесь только два стыка между позициями. Сравнения ограничены этой серией.</p>
    <div class="paper">{grid}</div>
    <p class="caption">Четыре целевые задачи × пять банков × три поддержки. N — число карт для расчёта бит на задачу. Для узких форм указаны MAC при пропуске нулевых ветвей.</p>
    <p>Разность между L3 и L2 составляет {signed(v["mean"])} п.п., 95% ДИ {ci(v)}. У смешанного L3 сокращается число ненулевых рёбер, а средняя точность близка к однородному варианту. Отдельный декодер проверил {number(replay["predictions"],0)} ответов, расхождений {replay["mismatches"]}.</p>
    <details><summary>Семь контрастов и развёртка L3 #{example["l3"]}</summary>
    <div class="paper">{contrasts}</div>
    <p>У L3 из 64 ID в среднем {number(live["id_types"])} используются. После учёта дублей и симметрий остаётся {number(live["live"])} различных активных определений. В обоих слоях встречается {number(live["shared_blocks"])}.</p>
    <div class="duo"><div class="paper"><h3>Четыре матрицы 2×2</h3>{scalar}</div>
    <div class="paper"><h3>Одно определение, {len(example["placements"])} размещений</h3>
    <p>В первом банке и первом повторе L3 #{example["l3"]} вызывает L2 #{example["parts"][0]["l2"]} и L2 #{example["parts"][1]["l2"]}. Выход первой пары идёт во вторую через tanh. На последнем стыке действует общая нормировка.</p>{repeats}</div></div>
    </details></section>'''


def bank_panel(file):
    records=read(file)
    body=[]
    for k in KEYS:
        v=records[k]["mean"]
        body.append([LABEL[k],percent(v["relative_shift"]),percent(v["sign_flips"]),
                     percent(v["row_refs_changed"]) if "row_refs_changed" in v else "—",
                     percent(v["l2_changed"]) if "l2_changed" in v else "—"])
    tbl=table(["Вариант","Сдвиг банка","Смена знака","Смена ссылок","Изменённые L2"],body)
    return f'''<details><summary>Изменились ли сами определения на источнике?</summary>
    <div class="paper">{tbl}</div>
    <p>Сравнение с инициализацией по 20 банкам. Сдвиг весов нормирован на исходную норму. У двух иерархических вариантов после обучения изменились все 160 определений в каждом. При независимой случайной перезаписи ожидалось бы изменение 15 из 16 ссылок, или 93,75 %. Само число изменений не устанавливает полезность выученных связок.</p></details>'''


def disjoint_panel(file):
    d=read(file)
    body=[]
    for k in ("fl","hl"):
        a=d["results"][k]
        for mode,label in [("ordinary","Обычные выборки"),("disjoint","Без совпадений"),("half","50 % совпадений")]:
            v=a[mode]
            change=a.get(mode+"_minus_disjoint")
            body.append([LABEL[k],label,number(v["within"]),number(v["between"]),
                         signed(v["gap"]["mean"]),ci(v["gap"]),
                         signed(change["mean"]) if change else "—",ci(change) if change else "—"])
    tbl=table(["Вариант","Поддержка","Внутри, %","Между, %","Разрыв","95% ДИ","Δ к раздельным","95% ДИ"],body)
    return f'''<details open><summary>Контроль пересечений на validation</summary>
    <p>Категории 12–15, общий старт, десять банков, три повторения. В первой серии поддержки независимо выбраны по обычному правилу. Во второй заменили повторяющиеся снимки изображениями того же класса. В третьей задали ровно 50 общих изображений из 100. Сравниваем долю разных адресов, разрыв и его изменение в п.п.</p>
    <div class="paper">{tbl}</div>
    <p class="caption">Этот опыт выполнен на CPU после обнаружения возможного влияния пересечений. Запросы test не использовались. Интервал рассчитан по десяти средним банков. Отдельные пары поддержек не считаются независимыми.</p></details>'''


def precision_panel(path,primary_rows,operator):
    d=read(path)
    gpu=""
    repeat=operator/"replay-all.json.gz"
    if repeat.exists():
        import gzip,json
        with gzip.open(repeat,"rt") as f:check=json.load(f)
        hashes={r["id"]:r["pred_hash"] for r in primary_rows}
        n=sum(r["n"] for r in primary_rows)
        if (check["device"]!="cuda" or check["queries"]!=n or check["mismatch"]
                or check["prediction_sha256"]!=hashes):
            raise ValueError("Unexpected CUDA hard replay")
        gpu=f"""<p>При повторной сборке жёстких графов на CUDA совпали все {len(hashes)} хешей исходных прогнозов, всего {number(n,0)} ответов. В этот повтор входит исходный класс 0 для снимка №4892. Повтор использует готовые решения и не включает новое обучение.</p>"""
    body=[]
    for k,z in d["by_method"].items():
        body.append([LABEL[k],z["maps"],z["hash_matches"],number(z["n"],0),z["mismatches"],
                     number(z["gpu_correct"],0),number(z["cpu_correct"],0)])
    tbl=table(["Вариант","Карт","Совпало SHA","Ответов","Различий","Верно RTX","Верно CPU"],body)
    return f'''<details open><summary>Проверка всех дискретных карт основного сравнения</summary>
    <p>Все 1600 карт упакованы и прочитаны заново. Вход восстановлен из пикселей. Разреженное исполнение NumPy FP32 сопоставлено с полной последовательностью предсказаний RTX. Первичная точность в отчёте взята из замороженных журналов GPU.</p>
    <div class="paper">{tbl}</div>
    {gpu}
    <p>При сравнении RTX с CPU различается один из 800 000 ответов. В варианте 1 на задаче 18 для снимка №4892 GPU выбрал локальный класс 0, CPU — правильный класс 2. В расчёте CPU зазор между этими классами около 0,000018. Замена одного ответа сдвигает среднюю точность этого варианта на 0,0005 п.п.</p>
    <p>Квантизация только головы до Q4 проверена отдельно на реальных двоичных потоках. На 1600 картах число верных ответов совпало с результатом независимого расчёта FP64. При повторной адаптации идентичность готовых карт не гарантирована. На validation при сравнении CPU и GPU для одной общей библиотеки совпало только 7 из 144 хешей предсказаний повторно обученных карт.</p></details>'''


def energy_panel(path):
    data=read(path)
    rows=[]
    for k in KEYS:
        d=data[k]
        rows.append([LABEL[k],d["minimum_positive"],*[number(d["mean"][j]) for j in
                     ("n_image","n90_image","n_support","n90_support")],percent(max(d["saturation"]))])
    grid=table(["Метод","Ненулевых, мин.","N на снимок","90 %","N по поддержке","90 %","Пик насыщения"],rows)
    return f'''<details open><summary>Сколько из 64 входов реально влияет на ответ?</summary>
    <p>Для каждого входа e — сумма квадратов производных пяти центрированных логитов по этому входу. Эффективное число N = (Σe)² / Σ(e²) равно 64 при одинаковом влиянии и 1 при единственном ненулевом входе. Столбцы 90 % показывают, сколько самых чувствительных входов дают 90 % этой суммы.</p>
    <div class="paper">{grid}</div>
    <p>На 1600 картах исследованы только изображения поддержки. N сначала рассчитано отдельно по снимкам, затем для среднего распределения e по 100 изображениям каждой поддержки. В последнем столбце показана максимальная по стадиям доля |tanh| выше 0,95. Даже при полной достижимости вклад распределён неравномерно.</p></details>'''


def identity_panel(file):
    d=read(file)
    rows=[]
    for cohort,desc in [("main","Основной"),("common","Общий старт"),("validation","CPU validation")]:
        for m,by_mode in d[cohort].items():
            for mode,v in by_mode.items():
                title={"initial":"старт","final":"итог","ordinary":"обычные",
                       "disjoint":"раздельные","half":"50 % общих"}[mode]
                g=v["gap_pp"]
                bounds="["+"; ".join(number(g[k],3) for k in ("relabel_p025","relabel_p975"))+"]"
                rows.append([desc,LABEL[m],title,number(v["hamming"]["accuracy"]),
                             number(v["histogram"]["accuracy"]),number(g["actual"],3),bounds])
    grid=table(["Серия","Вариант","Карты","По местам, %","По долям, %","Разрыв, п.п.","Перестановки"],rows)
    v=d["main"]["hl"]["final"]
    return f'''<details><summary>Можно ли распознать задачу по маршрутам другого банка?</summary>
    <p>Для каждой карты исключили из сравнения все карты с тем же банком или тем же номером поддержки. Задача предсказывается по близости ко всем оставшимся картам четырёх известных категорий. В основном опыте для №4 по отдельным позициям удалось угадать {number(v["hamming"]["accuracy"])} %, по долям маршрутов в слоях — {number(v["histogram"]["accuracy"])} %. Случайный уровень 25 %. Устойчивого признака категории между банками не видно.</p>
    <div class="paper">{grid}</div>
    <p>По местам использовано среднее расстояние Хэмминга. По долям — евклидово расстояние до среднего вектора частот в каждом слое. При ничьей зачёт делится поровну. Разрыв показывает, на сколько п.п. карты других задач различаются сильнее карт своей задачи. Последний столбец — центральные 95 % разрывов при всех перестановках ID категорий внутри повторов с общей перестановкой для всех банков. Карты зависимы. Эти границы служат ориентиром для масштаба. Статистических выводов по ним не делаем.</p>
    <p class="caption">Диагностика добавлена после анализа расстояний. Она использует только адреса маршрутов и ID задач. Метки и предсказания тестовых изображений не нужны.</p></details>'''


def shape_panel(folder):
    d=read(folder/"summary.json")
    devices=read(folder/"devices.json")
    def dims(shape):
        return [int(x) for x in shape.split("x")]
    sizes=[]
    for shape in sorted(d["by_shape"],key=dims):
        row=d["by_shape"][shape]
        w,l=dims(shape)
        delta=row["vs_64x8"].get("hl") if row.get("vs_64x8") else None
        sizes.append([f"{w} × {l}",w*l,*[number(row["accuracy"][k]) for k in KEYS],
                      signed(delta["mean"]) if delta else "—",ci(delta,True) if delta else "—"])
    sizes=table(["W × L","Мест","1","2","3","4","Δ 4","ДИ × 24"],sizes)
    changes=[]
    for k in KEYS:
        row=devices[k]
        z=row["replayed_subset"]
        changes.append([LABEL[k],signed(row["delta"]["mean"]),ci(row["delta"]),
                        f'{row["identical_prediction_hashes"]} / {row["pairs"]}',
                        f'{z["different"]} / {z["queries"]}'])
    changes=table(["Метод","CPU − RTX","95% ДИ","Тот же хеш","Разных ответов¹"],changes)
    return f'''<details><summary>Одна библиотека для 64–2048 размещений · validation, CPU</summary>
    <p>Проверка без переобучения исходного словаря. У всех четырёх методов те же строки варианта 4, у 3 и 4 те же определения. На каждой из четырёх категорий 12–15 для каждой формы заново обучались карта и голова. Три независимых банка × три поддержки × 20 меток на класс. Исследовательская серия после заморозки, только official train.</p>
    <div class="paper">{sizes}</div>
    <p>Точность в %. Δ 4 — отличие варианта 4 от его же формы 64 × 8 в п.п., поправка на шесть изменений формы у каждого из четырёх методов. Расширение сети меняет и разрешение входа, и число весов головы. Словарь технически переносится, но интервалы слишком широки для вывода о равенстве точности.</p>
    <h3>Повторное обучение на другом устройстве</h3>
    <div class="paper">{changes}</div>
    <p>Сравнивались одни и те же данные, библиотеки и параметры адаптации при W64 L8. Устройства, версии PyTorch и реализация Adam различались. Даже при близких средних точностях меняются отдельные прогнозы. ¹ Последний столбец рассчитан на подмножестве сохранённых карт первого банка и первой поддержки.</p></details>'''


def fold_panel(folder):
    orig=read(folder/"summary.json")
    isolated=read(folder/"isolated"/"summary.json")
    rows=[]
    for k in KEYS:
        d=isolated[k]
        if d["differences"] or orig[k]["differences"]:
            raise ValueError("Folded reference changed predictions")
        rows.append([LABEL[k],percent(d["hidden_match"]),percent(d["output_match"]),
                     number(d["mac"],0),percent(d["mac_saved"]),
                     number(orig[k]["timings"]["100"]["paired_ratio"]),
                     *[number(d["timings"][b]["paired_ratio"]) for b in ("1","32","100")]])
    costs=table(["Метод","Скрытые","Выходы","MAC","Экономия","B100","Изол. B1","B32","B100"],rows)
    return f'''<details><summary>Что даёт объединение одинаковых строк на CPU?</summary>
    <p>При совпадении строк первой стадии её скрытые значения равны. Сумму a·h + b·h можно заменить на (a + b)·h. Если совпадают строки второй стадии, одно число поступает сразу на два выхода. Все 160 000 ответов на поддержке сохранились. Размер файла не менялся.</p>
    <div class="paper">{costs}</div>
    <p>Первые две доли показывают частоту совпадений. Показана экономия от 4416 MAC на изображение. Последние четыре столбца — время обычного разреженного исполнения, делённое на время с объединением. Значения выше единицы означают ускорение. Сначала показан результат исходной компиляции, затем трёх батчей при изоляции функций. Измерения на четырёх картах каждого варианта после 20 прогревов и в 15 сериях. Сокращение MAC не гарантирует ускорения.</p></details>'''


def rewire_panel(path,common):
    data=read(path)
    labels=dict(same="Та же задача",other="Другая задача",shuffled="Перестановка",
                initial="Начальные",learned="Обучаемые")
    scores=table(["Маршруты","Точность, %"],
                 [[label,number(data["means"][key])] for key,label in labels.items()])
    rows=[]
    for contrast,v in data["effects"].items():
        a,b=contrast.split("-")
        d=v["crossed"]
        rows.append([labels[a]+" − "+labels[b].lower(),signed(d["mean"]),ci(d),ci(d,True),ci(v["banks"])])
    deltas=table(["Разность","п.п.","95% ДИ","ДИ × 5","По банкам"],rows)
    def contrast_text(key):
        v=data["effects"]["same-"+key]["crossed"]
        sign="+" if v["mean"]>0 else ""
        return f'{sign}{number(v["mean"],3)} [{number(v["lo"],3)}; {number(v["hi"],3)}]'
    gap=read(path.parents[1]/"export-disjoint"/"summary.json")["results"]["hl"]["disjoint"]["gap"]
    context=""
    if common:
        main_gap=common["hl"]["gap_change_across_banks"]
        context=f'В тестовых категориях при общем старте межзадачное расстояние Хэмминга у варианта 4 превышало расстояние внутри задачи на {number(main_gap["mean"])} п.п. '
    return f'''<details><summary>Можно ли перенести сами связи, заново обучив адреса?</summary>
    <p>На четырёх validation-категориях проверили уже обученные маршруты от другой выборки той же задачи и от другой задачи. Банк, определения, начальные адресные логиты, начальная голова, поддержка получателя и его запросы совпадают внутри каждой пары. Из ранее обученной карты берём только связи. Адреса и голова адаптируются заново.</p>
    <p>Парные разности по исходным числам верных ответов, в п.п. с номинальными 95% интервалами. Своя задача минус чужая {contrast_text("other")}. Своя минус перестановка {contrast_text("shuffled")}.</p>
    <div class="duo"><div class="paper">{scores}</div><div class="paper">{deltas}</div></div>
    <p>{context}На непересекающихся поддержках validation разрыв составил {number(gap["mean"],3)} п.п. Сходство связей одной задачи видно по расстояниям. Выигрыш в точности от выбора именно этих связей при новой адаптации адресов установить не удалось.</p>
    <p>Три непересекающиеся поддержки по 20 изображений каждого класса. В следующем повторе по циклу берём маршруты той же либо другой категории. Перестановка меняет позиции донора той же задачи внутри каждого слоя. Она сохраняет частоты четырёх смещений, число мостов и распределение расстояний, но может менять охват вторыми входами. В варианте с начальными связями они заморожены при старте. Обучаемые связи заново адаптируются на поддержке получателя. Маршруты при повторном обучении совпали с исходной серией во всех 120 картах.</p>
    <p>Контроли с донорами используют дополнительные метки. Поэтому главный интерес представляет именно сравнение доноров. Исследовательский опыт на CPU после просмотра основного результата. В завершённых запусках {number(data["steps"],0)} обновлений только на official train за {number(data["seconds"]/60,1)} мин. После прерывания процесса расчёт продолжен с восьмого банка. Незавершённая часть не входит в счётчик. Категории и поддержки повторно используются как доноры, поэтому интервалы приближённые. Последний столбец учитывает только вариацию средних десяти банков при данных задачах и выборках.</p></details>'''


def depth_followup(extra,folds):
    secondary=read(extra)
    scores=secondary["results"]
    curves=[]
    for mixed in ["","-mixed"]:
        for depth in [1,2,3]:
            model=f"L{depth}"+mixed
            curves.append([model.replace("-mixed"," · смесь"),
                           *[number(scores[f"{model}/{shot}/original"]["mean"]) for shot in (5,20,100)]])
    grid=table(["Вариант","5","20","100"],curves)
    interventions=[]
    for mixed in ["","-mixed"]:
        for op,name in (("rotate_l3","Сдвиг L3"),("rotate_l2","Сдвиг L2"),("rms","Случайный RMS")):
            model="L3"+mixed
            v=secondary["contrasts"][f"{model}/20/original vs {model}/20/{op}"]
            interventions.append([model.replace("-mixed"," · смесь"),name,signed(v["mean"]),ci(v),ci(v,True)])
    replacement=table(["Модель","Замена","Δ, п.п.","95% ДИ","ДИ × 6"],interventions)
    rotations=[]
    for z in read(folds):
        rotations.append([z["fold"]+1,*[number(z["acc"][k]) for k in ("l1","l2","l3","rms")],
                          signed(z["contrasts"]["rms"]["mean"]),ci(z["contrasts"]["rms"])])
    checks=table(["Разбиение","L1","L2","L3","RMS","L3 − RMS","95% ДИ"],rotations)
    return f'''<details><summary>Дополнительные проверки L3 на других поддержках и разбиениях</summary>
    <p>Повторное использование официальных запросов без подбора. Слева точность при разном числе примеров на класс. При 20 использована исходная CPU-серия. Справа — разность между L3 и заменой при 20 метках с новой адаптацией карты. Сдвиг циклически меняет второй компонент соответствующего уровня. Случайный контроль сохраняет нормы строк.</p>
    <div class="duo"><div class="paper">{grid}</div><div class="paper">{replacement}</div></div>
    <p>Отдельная проверка использует только 12 исходных категорий, по восемь для библиотек и четыре для переноса. Для каждого разбиения восемь банков и три выборки поддержки. Оценки зависимы между разбиениями. Преимущество L3 над плоским L1 по средним есть во всех трёх разбиениях, над случайным контролем с теми же нормами — лишь в одном.</p>
    <div class="paper">{checks}</div></details>'''


def entropy_panel(path):
    d=read(path)
    grid=[]
    for k in KEYS:
        item=d[k]
        z=item["complete"]["16"]
        grid.append([LABEL[k],number(item["indices"]["fallback_pct"]),
                     number(item["routes"]["fallback_pct"]) if "routes" in item else "—",
                     number(z["raw_bits"],0),number(z["stored_bits"]),number(-z["saving_pct"],3)])
    costs=table(["Метод","Откат адресов, %","Откат связей, %","Было бит","Стало бит","Рост, %"],grid)
    return f'''<details><summary>Можно ли ещё сжать адреса без потерь?</summary>
    <p>Для каждого из 1600 файлов с одной картой опробовано арифметическое кодирование потока адресов и, где есть, маршрутов. При невыгодном кодировании оставляли исходный поток. Оплачен в том числе байт режима. Все файлы восстановились побитно. В среднем при N = 16 служебные данные перекрыли экономию.</p>
    <div class="paper">{costs}</div></details>'''


def switch_panel(path):
    d=read(path)
    measurements=[]
    for k,label in [("fixed","Фиксированный"),("permute_random","Оба · случайно"),
                    ("permute_learned","Оба · обучение"),("duplicate_random","Один · случайно"),
                    ("duplicate_learned","Один · обучение"),("independent_random","Раздельно · случайно"),
                    ("independent_learned","Раздельно · обучение")]:
        v=d["methods"][k]
        measurements.append([label,number(v["coverage"]),number(v["changed"]),number(v["query"]["mean"]),
                             number(v["total_bits"]["16"]/16,1)])
    grid=table(["Правило","Охват, %","Смена, %","Точность, %","Бит при N=16"],measurements)
    delta=d["delta"]["permute_learned-duplicate_learned"]
    return f'''<details><summary>Помогает ли полный охват вторыми входами?</summary>
    <p>В отдельном опыте на исходных данных у двух размещений общая пара возможных источников. Одно двоичное решение либо меняет порядок и использует оба источника, либо выбирает один на двоих. При раздельном выборе возможности шире, но нужно два бита. Первые входы сохраняются.</p>
    <div class="paper">{grid}</div>
    <p>В обучаемых версиях с равной ценой разность между 100 % и 50 % охвата составила {signed(delta["mean"])} п.п., номинальный 95% ДИ {ci(delta)}. Источник 0–7, проверка на 8–11, восемь банков и три поддержки. Охват описывает только вторые порты. Стоимость в последнем столбце рассчитана на одну задачу.</p></details>'''


def stability_panel(path):
    d=read(path)
    def estimate(v):
        return f'{number(v["mean"],3)} [{number(v["lo"],3)}; {number(v["hi"],3)}]'
    rows=[]
    for tag,name in [("shapley","Вклад"),("count","Частота")]:
        for suffix,scope in (("within","Одна задача"),("between","Разные задачи"),("gap","Разность")):
            v=d["all"]
            rows.append([name,scope,*[estimate(v[f"{tag}_{suffix}_{metric}"])
                                      for metric in ("correlation","same_top")]])
    cols=table(["Профиль","Пары карт","Корреляция","Совпадает лидер, %"],rows)
    v=d["all"]
    core=d["without_first"]
    parts=['<svg viewBox="0 0 680 245" role="img" aria-label="Корреляция по двадцати банкам">']
    y=lambda value:118-94*value
    for level in [-1,-.5,0,.5,1]:
        line="#6a7c8c" if level==0 else "#d6dfe4"
        parts.append(f'<path d="M51 {y(level)}H660" stroke="{line}"/><text x="40" y="{y(level)+5}" font-size="14" text-anchor="end">{number(level,1)}</text>')
    for seed,z in sorted(d["banks"].items()):
        x=65+(int(seed)-200)*30.7
        parts.append(f'<text x="{x}" y="233" font-size="12" text-anchor="middle">{seed}</text>')
        for field,color,label in [("shapley_between_correlation","#00796b","Между задачами"),("frequency_value_correlation","#b54124","Частота и вклад")]:
            parts.append(f'<circle cx="{x}" cy="{y(z[field])}" r="4.7" fill="{color}" stroke="white"><title>{label} · банк {seed} · {number(z[field],3)}</title></circle>')
    chart="".join(parts)+"</svg>"
    return f'''<h3>Что сохраняется при смене задачи</h3>
    <div class="duo"><div class="paper">{chart}<p class="caption">По горизонтали ID банка, по вертикали корреляция. <b style="color:#00796b">Бирюзовые</b> точки сравнивают вклад одних и тех же восьми определений между задачами. <b style="color:#b54124">Красные</b> — частоту и вклад внутри одной карты.</p></div>
    <div class="paper"><h3>Все 400 карт варианта 4</h3>
    <p>Средняя межзадачная корреляция вкладов {estimate(v["shapley_between_correlation"])}. На двух разных задачах лидер по вкладу совпал в {number(v["shapley_between_same_top"]["mean"])} % пар. При случайном соответствии ID ожидалось бы 12,5 %.</p>
    <p>Самый частый тип лидирует по вкладу в {number(v["frequency_value_same_top"]["mean"])} % карт. Частота слабо связана с ценностью. Общая роль определения может отражать устройство самого словаря. Этот расчёт не сравнивает его со случайной библиотекой.</p></div></div>
    <details><summary>Как сравнивались вклады и частоты на 400 картах</summary>
    <p>Расширение после просмотра первого банка. Для каждой карты посчитали точность всех 256 подмножеств восьми типов. На {number(d["predictions"],0)} ответов с учётом повторов приходится 2000 разных изображений. При включении всех типов совпало {d["match"]} из {d["maps"]} хешей предсказаний. Подсчёт шёл на CPU.</p>
    <p>Отключение одного типа L2 обнуляет оба выхода второй стадии во всех его размещениях до суммирования на стыке. Вклад Шепли — средняя прибавка к точности при включении типа во всех возможных порядках включения восьми типов. Маршруты, адреса, банк и голова заморожены. Это вклад в готовое решение. При переобучении карты с другим словарём результат может измениться.</p>
    <p>Фиксированы категории 16–19 и пять повторов поддержки. Внутри задачи между разными повторами совпадает в среднем 4,925 из 100 обучающих изображений, от 1 до 10. Между задачами общих изображений поддержки нет. Парная разность корреляций вкладов внутри и между задачами {estimate(v["shapley_gap_correlation"])}. Выделить специфичную для задачи часть вклада из этой разности не удаётся.</p>
    <p>В каждой паре один и тот же банк и разные выборки поддержки. Сравнили два вектора из восьми вкладов по коэффициенту Пирсона и проверили совпадение лидеров. Для сравнения повторили расчёт по частотам. Независимая перестановка ID даёт в среднем нулевую корреляцию и 12,5 % совпадений лидера.</p>
    <div class="paper">{cols}</div>
    <p>В каждой карте в среднем {number(v["positive"]["mean"])} из восьми вкладов положительны. Самый частый тип получает {number(v["most_frequent"]["mean"])} п.п., самый влиятельный по итогам расчёта — {number(v["strongest"]["mean"])} п.п. Корреляция частоты и вклада в одной карте {estimate(v["frequency_value_correlation"])}. После исключения первого банка межзадачная корреляция вкладов составляет {estimate(core["shapley_between_correlation"])}.</p>
    <p class="caption">Разность — одна задача минус разные задачи. Сначала усредняли 40 и 120 зависимых пар внутри банка. В скобках описательные 95% интервалы по средним банков при фиксированных данных. При ничьей делим зачёт поровну. При нулевом разбросе задаём корреляцию ноль, таких профилей вклада {d["flat"]["shapley"]}, частот {d["flat"]["count"]}. Одинаковые ID разных банков между собой не сравниваются.</p></details>'''


def gradient_panel(path):
    d=read(path)
    rows=[]
    for label,k in [("Основные","main"),("Валидация","val")]:
        for variant in ("fl","hl"):
            v=d[k+"_"+variant]
            rows.append([label+" · "+variant.upper(),*[number(100*v[j]["mean"]) for j in
                ("better","worse","neutral","sign_agree","baseline","recall","precision","best")]])
    grid=table(["Поддержка","Лучше","Хуже","Ноль","Знак","Всегда хуже","Полнота","Точность улучшений","Лучшая из 3"],rows)
    return f'''<details><summary>Что предсказывает градиент при полной замене одного маршрута?</summary>
    <p>В основных задачах проверили только поддержку. Для каждой из 40 карт по очереди меняли 512 маршрутов на каждый из трёх альтернативных вариантов. На валидации заново адаптировали 40 карт. Итого 122 880 замен при неизменных остальных параметрах. Для каждого варианта и набора данных взяли четыре задачи, пять банков и одну поддержку.</p>
    <div class="paper">{grid}</div>
    <p class="caption">Все значения в процентах. Сравнивается кросс-энтропия на поддержке до и после замены. Для знака и постоянного прогноза «хуже» оставлены одни и те же ненулевые случаи. Полнота показывает долю найденных улучшений среди всех реальных, точность — долю реальных среди предсказанных. Последняя колонка проверяет выбор лучшей из трёх альтернатив даже там, где выгоднее оставить исходную.</p>
    <p>На основных задачах точность знака FL уступила прогнозу «хуже» на {number(-100*d["main_fl"]["excess"]["mean"])} п.п., HL превысила его на {number(100*d["main_hl"]["excess"]["mean"])} п.п. У обоих высокая полнота соседствует с множеством ложных улучшений. Направление оценивается разностью производных по коэффициентам нового и старого входа. Логиты выбора и состояние Adam не сохранялись. Локальная оценка в конце обучения не показывает, насколько STE помог за всю траекторию.</p></details>'''


def inner_panel(path,head):
    d=read(path)
    rows=[]
    labels={"persistent":"Постоянные карты","reset_support":"Сброс","reset_query":"Сброс и обмен","rms":"Случайный банк с тем же RMS"}
    for k,v in d["methods"].items():
        row=[k if head else labels[k],number(v["support"]),number(v["query"]["mean"],3)]
        if head:row.extend(number(v["cost"][n]["total"],0) for n in ("1","16"))
        rows.append(row)
    cols=["Схема","Поддержка, %","Запросы, %"]
    if head:cols.extend(["Бит при N=1","Бит при N=16"])
    grid=table(cols,rows)
    key="hl_l0-hl_fixed" if head else "reset_query-reset_support"
    delta=d["contrasts"][key]
    title="Можно ли обойтись без новых вещественных весов?" if head else "Если сбрасывать карты при обучении банка"
    intro=("Сравнили чтение после четырёх блоков HL и напрямую с входа 8×8. В L0 все 325 коэффициентов и смещений выбираются из 32 скаляров банка. Троичная голова выбирает из −1/8, 0 и 1/8. Фиксированное чтение группирует индексы по остатку от деления на пять с нормировкой по корню размера группы. Прямая фиксированная схема вообще не обучается." if head else
           "Банк обновляли 72 раза. Перед каждым шагом две карты на категорию обучали по десять шагов на разных примерах. Карты либо сохраняли между шагами банка, либо сбрасывали. В третьей схеме при обновлении банка карты обменивались примерами. В контроле случайные исходные веса приведены к среднеквадратическому масштабу после обмена.")
    message=("Разность между чтением HL из L0 и фиксированным чтением" if head else "При сбросе карт эффект обмена примерами")
    note=("Цена всех задач по формату AH3 с заголовком, идентификаторами классов, общими данными и дополнением до байта. N=16 — проекция. Простая троичная голова обходится без банка и маршрутов. Все двенадцать номинальных интервалов содержат ноль. Повторены 384 000 ответов на запросах." if head else
          "При сбросе без обмена самая высокая точность на поддержке и самая низкая на запросах. Повторены 192 000 ответов на запросах.")
    return f'''<details><summary>{title}</summary><p>Исследовательская серия на обучающей части CIFAR-100. Исходные категории 0–7, проверка на 8–11. Восемь банков, три выборки по 20 изображений на класс. {intro}</p>
    <div class="paper">{grid}</div><p>{message} составляет {signed(delta["mean"])} п.п., номинальный парный 95% ДИ {ci(delta)}. {note}</p></details>'''


def skip_panel(path):
    d=read(path)
    rows=[]
    for key,description in zip("ABCD",["Обычные · случайные","Обычные · обучаемые",
                                      "Пропуски · случайные","Пропуски · обучаемые"]):
        v=d["methods"][key]
        vals={k:x["mean"] for k,x in v.items()}
        rows.append([key+" · "+description,number(vals["query"],3),number(vals["flip"],3),
                     number(vals["skip1"]+vals["skip2"]),number(vals["length"],3),
                     number(vals["shortest"],0)])
    grid=table(["Связи","Тест внутри train, %","После замены, %","Пропуск, %","Средний путь","Минимум"],rows)
    diff=d["delta"]["D-B"]
    return f'''<details><summary>Можно ли сократить путь, сохранив два бита на маршрут?</summary>
    <p>Внутренняя проверка CIFAR-100 на обучающих данных. Восемь банков обучены на категориях 0–7, новые карты собраны для 8–11 с тремя поддержками по 20 примеров на класс. В C и D два дальних адреса читают значения на один или два блока раньше. Если такого блока нет, используется вход. Выбор глубины связан с пространственным сдвигом.</p>
    <div class="paper">{grid}</div>
    <p>Среди обучаемых схем кратчайший путь от входа до логита сократился с девяти до пяти рёбер. Изменение точности D − B составило {signed(diff["mean"])} п.п., 95% ДИ {ci(diff)}, после поправки на девять сравнений {ci(diff,True)}. Преимущество по точности не установлено. Для столбца «После замены» у готовой карты меняли только правило чтения дальних адресов на противоположное. Остальные параметры и коды сохраняли.</p></details>'''


def consistency_panel(path):
    d=read(path)
    def row(k,label):
        v=d[k]
        effect=v["rep_minus_seed"]
        return [label,*map(number,v["means"]),signed(effect["mean"]),ci(effect)]
    cols=["Метод","Другой seed","Другая поддержка","Меняются оба","Вторая − первая","95% ДИ"]
    body=[row(k,LABEL[k]) for k in KEYS]
    body.extend([row("random_graph","Случайный граф"),row("rms","Случайный банк RMS"),
                 row("head","Прямая голова")])
    matched=[row(k+tag,k.upper()+" · "+name) for k in ("fl","hl") for tag,name in
             [("_matched","обычный старт"),("_common","общий старт")]]
    first,second,_=d["hl"]["means"]
    rep=d["hl_common"]["rep_by_seed"]
    diff=d["hl_common"]["ordinary_minus_common"]
    ordinary=d["hl_matched"]["rep_by_seed"]
    return f'''<details><summary>Расхождение прогнозов HL при смене rep (поддержка и старт карты) и seed (банк и старт карты)</summary>
    <p>Запросы и истинные метки неизменны. Сравниваем предсказанные классы одного и того же изображения. У варианта 4 при смене seed меняются банк и начальная карта, поддержка сохраняется. Расходятся {number(first)} % прогнозов. При смене rep меняются поддержка и начальная карта, банк сохраняется. Расходятся {number(second)} % прогнозов. Оба ответа могут быть неверными.</p>
    <div class="paper">{table(cols,body)}</div>
    <p>В обычной серии оба фактора меняют начальную карту. У прямой головы seed меняет только инициализацию. Для каждой задачи взяты все пары разных запусков среди 20 seed и пяти повторов. В первых трёх столбцах 950, 200 и 3800 пар соответственно. Проценты посчитаны по одним и тем же 500 запросам внутри задачи. Разные выборки поддержки одной задачи могут пересекаться.</p>
    <div class="paper">{table(cols,matched)}</div>
    <p>Нижняя таблица ограничена одинаковыми пятью seed и тремя повторами, по 30, 15 и 60 пар. В строках с общим стартом при одном seed сохраняется также инициализация карты. В этом режиме при смене только поддержки у HL различаются {number(rep["mean"],3)} % прогнозов. Отдельный 95% интервал [{number(rep["lo"],3)}; {number(rep["hi"],3)}] % рассчитан по пяти средним банков с четырьмя степенями свободы. Задачи, выборки и старт каждого банка зафиксированы.</p>
    <p>На совпадающих пяти банках и трёх поддержках при обычном старте у HL расходятся {number(ordinary["mean"],3)} % прогнозов, 95% ДИ [{number(ordinary["lo"],3)}; {number(ordinary["hi"],3)}] %. Обычный старт минус общий даёт {number(diff["mean"],3)} п.п., 95% ДИ [{number(diff["lo"],3)}; {number(diff["hi"],3)}] по пяти парным средним банков. Пять файлов библиотек совпали побайтно. Во всех 60 парах совпали хеши библиотек, поддержки и запросов. Интервал допускает оба направления изменения. Оценка по 20 банкам и пяти поддержкам в эту разность не входит.</p>
    <p class="caption">Дополнительный анализ по сохранённым прогнозам. В обеих таблицах для разностей в п.п. приведены описательные 95% интервалы по четырём средним задач при фиксированных банках, выборках и запросах. Пары разделяют запуски и не считаются независимыми наблюдениями.</p></details>'''


def cross_init_panel(folder):
    """Check archived validation predictions and the delete-one-bank replicates."""
    import gzip,json
    from itertools import combinations
    import numpy as np
    from stats import t_critical
    d=read(folder/"summary.json")
    with gzip.open(folder/"rows.jsonl.gz","rt") as f:
        rows=list(map(json.loads,f))
    if len(rows)!=90:raise ValueError("Expected 90 runs")
    pred={(r["bank"],r["rep"],r["start"]):np.asarray(r["pred"],dtype=np.uint8) for r in rows}
    if len(pred)!=90 or any(p.shape!=(4,500) or p.max()>4 for p in pred.values()):
        raise ValueError("Bad crossed grid")
    hashes={}
    for r in rows:
        for key,axis in [("init","start"),("support","rep"),("query",None),("library","bank")]:
            idx=key,r.get(axis)
            if hashes.setdefault(idx,r[key])!=r[key]:raise ValueError("Unexpected "+key+" change")
    terms={k:[] for k in ("support","start","bank","support_start")}
    for a,b in combinations(sorted(pred),2):
        if a[0]!=b[0]:
            if a[1:]!=b[1:]:continue
            k="bank"
        else:
            k="start" if a[1]==b[1] else "support" if a[2]==b[2] else "support_start"
        terms[k].append((a[0],b[0],100*np.mean(pred[a]!=pred[b])))
    def means(exclude):
        q={k:float(np.mean([v for a,b,v in seq if exclude not in (a,b)])) for k,seq in terms.items()}
        for name in d["intervals"]:
            if "-" in name:
                u,v=name.split("-")
                q[name]=q[u]-q[v]
        return q
    all_banks=means(None)
    leave=[means(k) for k in range(200,210)]
    for k,v in d["intervals"].items():
        loo=[r[k] for r in leave]
        width=t_critical(9,.05)*3*np.std(loo)
        np.testing.assert_allclose([v["mean"],v["lo"],v["hi"],*v["leave_one_bank_out"]],
                                   [all_banks[k],all_banks[k]-width,all_banks[k]+width,*loo],atol=1e-8,rtol=0)
    def row(k,label):
        q=d["intervals"][k]
        return [label,number(q["mean"],3),f'[{number(q["lo"],3)}; {number(q["hi"],3)}]']
    body=[row(k,v) for k,v in [("support","Поддержка"),("start","Старт карты и головы"),
          ("bank","Банк с определениями"),("support_start","Поддержка и старт")]]
    pairs=[row(k,v) for k,v in [("support-start","Поддержка − старт"),("support-bank","Поддержка − банк"),
          ("bank-start","Банк − старт"),("support_start-support","Оба − поддержка")]]
    grid=table(["Меняем","Расхождение, %","95% ДИ"],body)
    contrasts=table(["Сравнение","Δ, п.п.","95% ДИ"],pairs)
    return f'''<details><summary>Отдельная проверка HL на валидации · какой фактор меняет прогнозы?</summary>
    <p>Для задач 12–15 каждый из десяти банков совместили с тремя выборками поддержки и тремя начальными состояниями карты и головы. Начало обучения одинаково для всех банков и поддержек при фиксированных задаче и номере старта. Внутри задачи сравниваются предсказания для одних и тех же 500 изображений. При смене поддержки в среднем совпадает {number(np.mean(d["support_overlap_of_100"]),3)} из ста изображений обучения.</p>
    <div class="duo"><div class="paper">{grid}</div><div class="paper">{contrasts}</div></div>
    <p>Смена поддержки затронула больше прогнозов, чем смена только старта или только банка. При этом один лишь новый старт менял ответ более чем на половине запросов. Эти доли нельзя складывать. Рост числа разногласий сам по себе не указывает на улучшение или ухудшение распознавания.</p>
    <p class="caption">Исследовательский опыт на CPU, {number(d["steps"],0)} обновлений и {number(d["queries"],0)} прогнозов. Все средние и интервалы повторно вычислены по сохранённым классам. Описательные 95% интервалы без поправки получены последовательным исключением каждого банка с пересчётом всей статистики и квантилем t с девятью степенями свободы. Задачи, поддержки и старты фиксированы. Основная тестовая серия в эти расчёты не входит.</p></details>'''


def rate_panel(path):
    d=read(path)
    rows=[]
    for method in KEYS:
        for rate,v in d["methods"][method].items():
            rows.append([method.upper(),number(float(rate)),number(v["query"]),number(v["nm3"]),
                         number(v["nm3e"]),number(v["indices_max"]),
                         number(v["routes_max"]) if "routes_max" in v else "—"])
    grid=table(["Метод","λ","Точность, %","NM3, Б","NM3E, Б","Ведущий адрес, %","Ведущий маршрут, %"],rows)
    delta=d["contrasts"]["hl_1.0"]["query"]
    hl=d["methods"]["hl"]
    cut=1-hl["1.0"]["nm3e"]/hl["0.0"]["nm3e"]
    return f'''<details><summary>Что меняется, если при обучении штрафовать разнообразие кодов?</summary>
    <p>На валидации 12–15 адаптировали новые карты с добавкой к функции потерь. Коэффициент λ задаёт вес оценки числа бит на размещение по энтропии адресов и маршрутов. Для каждого метода использовали пять банков и три поддержки. В итоговой цене одной карты учтены общая библиотека и служебные данные.</p>
    <div class="paper">{grid}</div>
    <p>У HL при λ=1 против λ=0 размер арифметически закодированной карты NM3E уменьшился на {percent(cut)}. При этом один маршрут занял {number(hl["1.0"]["routes_max"])} % позиций, один тип L2 — {number(hl["1.0"]["indices_max"])} %. Изменение точности {signed(delta["mean"])} п.п., номинальный парный 95% ДИ {ci(delta)}. Интервал допускает заметную потерю точности. Для тестовой серии этот штраф не подбирали.</p></details>'''


def precision_details(docs):
    p=read(docs/"audit-replay"/"precision-gpu.json")
    z=read(docs/"cross-shape"/"probe-diff.json")
    data=read(docs/"shared-start"/"summary.json")
    if p["query"]!=4892 or not p["pooled"]["gap"]<0<p["cpu_pooled"]["gap"]:
        raise ValueError("Unexpected pooled margins")
    pairs=data["comparisons"]
    rows=[]
    for k,name in [("native","CPU и RTX · штатно"),("shared_split","Общий старт и вход · Adam раздельно"),
                   ("shared_fused","Общий старт и вход · Adam fused"),("gpu_init_only","RTX · другой старт"),
                   ("gpu_pool_only","RTX · другое усреднение")]:
        r=pairs[k]
        if k.startswith("shared_") and not all(r["same_start"].values()):
            raise ValueError("Unmatched starting tensors")
        rows.append([name,number(r["step1"]["logits"]["max"],9),
                     *[str(r["final"][q]["different"])+" / "+str(r["final"][q]["n"]) for q in ("addr","routes","pred")]])
    grid=table(["Сравнение","Макс. Δ шага 1","Адреса","Маршруты","Прогнозы"],rows)
    c=z["cpu_gpu"]["first_change"]
    return f"""<details><summary>Почему при повторе меняются ответы?</summary>
    <h3>Одна готовая карта, два способа усреднения входа</h3>
    <p>Для №4892 повторили вычисления с высокой точностью. Разница логитов класса 2 и класса 0 при входе с GPU равна {number(p["pooled"]["gap"],10)}, при входе с CPU равна +{number(p["cpu_pooled"]["gap"],10)}. Изменения только усреднённых пикселей достаточно для смены класса. В исходном FP32 на RTX отрыв был {number(p["rtx_gap"],10)}.</p>
    <h3>Повторное обучение карты на валидации · один банк HL, seed 100</h3>
    <p>На четырёх задачах 12–15 при одинаковых ключах инициализации исходные дискретные адреса и маршруты совпали. Вещественные параметры старта расходились на величину до {number(max(v["max"] for v in data["initial"].values()),10)}. Первые расхождения маршрутов появились после шага {c["routes"]}, адресов после шага {c["addr"]}.</p>
    <div class="paper">{grid}</div>
    <p>Во второй и третьей строках вход и параметры старта побайтно одинаковы на CPU и RTX. Во второй строке параметры Adam обновляются по отдельным группам, в третьей применяется объединённая реализация Adam (fused). Во втором столбце максимальное абсолютное различие логитов первого прохода. Справа число различий после 200 шагов на одинаково упорядоченной поддержке. Для двух последних строк оба запуска выполнены на RTX. Версии PyTorch {data["torch"][0]} и {data["torch"][1]}. Один опыт показывает чувствительность траектории оптимизации к вычислениям. Оценивать по нему разброс качества между устройствами нельзя.</p></details>"""


def locality_panel(path):
    d=read(path)
    rows=[]
    for key,label in (("fixed","Фиксированная"),("random","Случайная"),("learned","Обучаемая")):
        scores=d["methods"][key]["query"]["each"]
        rows.append([label,*map(number,scores)])
    neighbors=d["methods"]["learned"]["nearest"]["each"]
    rows.append(["Соседи · обучаемая",*map(number,neighbors)])
    grid=table(["Связи","По строкам","Перестановка 1","Перестановка 2","Перестановка 3"],rows)
    fixed,random=[d["delta"][m]["contrast"] for m in ("fixed","random")]
    return f"""<details><summary>Важен ли исходный порядок пикселей?</summary>
    <p>Внутренняя проверка 0–7 → 8–11 только на обучающих данных CIFAR-100. После усреднения входа до 8×8 меняли порядок ячеек. Для каждого порядка заново адаптировали карту и голову при замороженной библиотеке HL. Восемь банков, три поддержки.</p>
    <div class="paper">{grid}</div>
    <p>Первые три строки показывают точность в процентах. Последняя — долю пар входов из соседних ячеек исходной сетки. Перемешивание нарушает и соседство, и соответствие порядку, на котором обучали библиотеку. Разделить эти эффекты нельзя.</p>
    <p>После перемешивания среднее изменение разности между обучаемыми и фиксированными связями составило {signed(fixed["mean"])} п.п., между обучаемыми и случайными — {signed(random["mean"])} п.п. Номинальные парные 95% интервалы {ci(fixed)} и {ci(random)} допускают оба направления эффекта.</p></details>"""


def target_panel(path):
    d=read(path)
    body=[]
    for k in ("fl","hl"):
        for mode,label in (("lambda0","Без штрафа"),("lambda1","λ = 1"),("target50","Цель 50 %"),("target75","Цель 75 %")):
            x=d["methods"][k][mode]
            body.append([k.upper(),label,number(x["query"]),number(x["nm3e"],1),
                         percent(x["indices_fraction"]),percent(x["routes_fraction"]),number(x["routes_max"])])
    grid=table(["Метод","Режим","Точность, %","NM3E, Б","Энтропия адресов","Энтропия связей","Ведущий маршрут, %"],body)
    v=d["methods"]["hl"]["target50"]
    q=d["contrasts"]["hl_target50-lambda0"]
    return f"""<details><summary>Как сохранить разнообразие маршрутов при сжатии</summary>
    <p>На валидации 12–15 проверили две цели для энтропии адресов и связей. Отдельно для каждого потока штрафовали отклонение от 50 % или 75 % максимальной энтропии. Пять банков, три поддержки, по 20 примеров на класс. Цену указали для одной задачи с библиотекой и головой FP32.</p>
    <div class="paper">{grid}</div>
    <p>При цели 50 % HL использует в среднем {number(v["indices_live"])} из восьми типов L2. Относительно исходной упаковки NM3 размер уменьшился на {number(v["saving"])} %. Изменение точности относительно обучения без штрафа {signed(q["mean"])} п.п., номинальный парный 95% ДИ {ci(q)}. Гарантировать потерю меньше 1 п.п. по этим данным нельзя.</p></details>"""


def episode_validation(path):
    d=read(path)
    body=[]
    for key,title in (("persistent","Сохранение карт"),("reset_support","Сброс"),("reset_query","Сброс и обмен"),
                      ("rms","Общий масштаб RMS"),("rms_rows","Масштаб RMS по строкам")):
        body.append([title,*[number(d["methods"][h][key][q]["mean"],3) for h in ("trained","fixed")
                             for q in ("support","query")]])
    grid=table(["Режим","Поддержка","Запросы","Поддержка · фикс.","Запросы · фикс."],body)
    a,b=[d["contrasts"][h+"_reset_query-reset_support"] for h in ("trained","fixed")]
    return f"""<details><summary>Повтор обмена примерами при обучении библиотеки на 12 категориях</summary>
    <p>Банк обучали на 0–11, новые карты адаптировали на валидации 12–15. Десять банков и пять поддержек. Первые две оценки точности в процентах относятся к обучаемой голове, последние две — к фиксированной. Два случайных контроля берут среднеквадратический масштаб обученных с обменом весов.</p>
    <div class="paper">{grid}</div>
    <p>При сбросе карт эффект обмена составил {signed(a["mean"])} п.п. с обучаемой головой и {signed(b["mean"])} п.п. с фиксированной. Номинальные парные 95% интервалы {ci(a)} и {ci(b)} включают ноль. Прежняя точечная оценка +2,73 п.п. получена на других категориях. В обоих опытах без обмена карта сильнее подгоняется к поддержке.</p></details>"""
