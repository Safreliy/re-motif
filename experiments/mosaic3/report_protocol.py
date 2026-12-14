"""Methods and validation results. Validation tables are recomputed from raw logs."""
from html import escape
from report_base import KEYS,number,signed,table
from report_results import ci
from select_gpu import rank
from export_replay import logs,read


def selection_data(root):
    results=[]
    for name,queues in [("primary",("recheck","val2")),("secondary",("val3",))]:
        rows=rank(*(root/path for path in queues))
        if rows!=read(root/(name+".json")):
            raise ValueError("Validation ranking changed "+name)
        results.append(rows)
    return results


def validation_table(rows):
    body=[]
    for r in rows:
        c=r["config"]
        fields=[k+"="+str(v) for k,v in c.items() if k not in ("W","L","K","M") and
                v!={"steps":200,"tau":.25,"lr":.02,"route_lr":.1,"addr_lr":.1}.get(k)]
        body.append([r["id"]," / ".join(str(c[k]) for k in "WLKM"),escape(", ".join(fields) or "—"),
                     *[number(r["methods"][k]) for k in KEYS],number(r["pct"],3)])
    return table(["ID","W / L / K / M","Изменения","1","2","3","4","Среднее, %"],body)


def control_validation(root):
    from collections import defaultdict
    from report_evidence import CONTROLS
    summary=read(root/"chosen_controls.json")
    rows=defaultdict(lambda:defaultdict(list))
    for r in logs(root/"tune"):
        method=r["method"]
        name="scale" if method=="random_bank" else "lr"
        if r["phase"]!="val":raise ValueError("Only validation allowed for control selection")
        rows[method][r["config"][name]].append(r["acc"])
    grid=[]
    for method,values in rows.items():
        if not (len(values)==4 and all(len(v)==36 for v in values.values())):
            raise ValueError("Incomplete tuning")
        score={j:100*sum(v)/len(v) for j,v in values.items()}
        picked=min(score,key=lambda a:(-score[a],a))
        if picked!=next(iter(summary[method]["params"].values())):
            raise ValueError("Control selection mismatch")
        cells=[number(j,3)+" → "+number(score[j])+" %" for j in sorted(values)]
        grid.append([CONTROLS[method],*cells,number(picked,3)])
    return table(["Контроль","Проба 1","Проба 2","Проба 3","Проба 4","Выбрано"],grid)


def independent_reference(root):
    r=read(root.parent/"audit-reference.json")
    values=r["max_abs"]
    bound=max(v for k,v in values.items() if k.startswith(("soft_","ste_")))
    return f"""<details><summary>Декодирование и производные</summary>
    <p>На {r["hard_models"]} малых моделях независимый эталон NumPy разворачивает каждое ребро и сравнивает прямой проход с обучающим кодом в FP64. Максимальное расхождение дискретного выхода равно {values["hard"]:.3g}. Разность до и после статической сборки — {values["compiled"]:.3g}.</p>
    <p>Для градиента использован комплексный шаг 10⁻²⁴ по двум направлениям на группу параметров и вход. У прямого дискретного выбора фиксируется вещественная часть, а мнимая следует релаксации softmax. Наибольшее абсолютное расхождение с autograd равно {bound:.3g}. Это проверка заданной оценки градиента, которая не гарантирует оптимальности дискретных адресов.</p></details>"""


def protocol_section(root):
    main,other=selection_data(root)
    win,aux=main[0],other[0]
    return f'''<section id="methods"><div class="eyebrow">Протокол и отбор</div>
    <h2>Что именно переносится</h2>
    <div class="duo">
    <div class="paper"><h3>Библиотека</h3>
    <p>Банк L0 содержит 16 строк из двух скаляров. Две выбранные строки образуют матрицу примитива L1 с двумя входами и двумя выходами. Макрос L2 связывает два таких примитива через tanh. Одно определение задаёт четыре адреса строк.</p>
    <p>На исходных задачах одновременно учатся строки, определения, карты и головы. К перекрёстной энтропии добавляется штраф 0,001 за оценку энтропии адресов. При переносе остаются замороженные строки и, для иерархии, восемь определений. Каждая новая задача получает свежую карту и голову.</p>
    <p>В основном опыте каждый вариант учит собственную библиотеку при парной инициализации. Отдельный контроль передаёт всем четырём один и тот же банк.</p></div>
    <div class="paper"><h3>Граф</h3>
    <p>Ширина W = 64. Восемь слоёв по две стадии, всего 512 мест. Как в Mosaic II, повторяются шаги d = 1, 2, 4, 8. Здесь пары замкнуты по модулю W, поэтому выход любого узла получает два вклада. Все связи ведут вперёд.</p>
    <p>Блок i читает i и i + s. В фиксированном варианте s = d. В обучаемом доступны d, шаг 1 (или 2 при d = 1), 17 и 33. Выходы идут к i и i + d независимо от выбора входа. Вклады делятся на √2 и суммируются до tanh.</p>
    <p>На прямом проходе выбирается один адрес через argmax. Градиент вычисляется через softmax с геометрическим снижением температуры от 1 до 0,25. Для исполнения адреса декодируются один раз.</p></div>
    </div>
    {independent_reference(root)}
    <h3>Разбиение до обучения</h3>
    <p>CIFAR-100 разбит по крупным категориям. 0–11 учат библиотеку, 12–15 задают валидацию, 16–19 отложены для главной проверки. Внутри каждой категории пять классов. В official train на класс выделено 100 изображений для проверки, остальные доступны для обучения или поддержки после контроля дубликатов. Итоговые запросы берутся из official test.</p>
    <p>На MNIST и Fashion-MNIST отложено по 500 изображений на класс из train. Во всех моделях каналы усредняются, значения переводятся в диапазон [−1, 1], затем адаптивное усреднение даёт 8×8. Для большей ширины предусмотрены сетки 8×16 и 16×16. Линейная голова видит только последний слой. При пяти классах у неё 325 параметров, или 10 400 бит.</p>
    <p>План и ID выборок определены до экспериментов. Коммит ec5a3f0 фиксирует параметры и проверки до открытия тестовых запросов. В ходе разработки были доступны валидационные метки обоих IDX-доменов, поэтому их результаты рассматриваются отдельно.</p>
    <details><summary>Отбор по validation · 17 основных и 7 дополнительных кандидатов</summary>
    <p>На каждого кандидата приходится 4 варианта × 4 задачи × 3 банка × 3 поддержки. Победитель по средней доле правильных ответов — {win["id"]} ({number(win["pct"],4)} %). Пилоты исключены. Повторный расчёт первой сетки берёт очищенные подвыборки. При равенстве приоритет у меньшего полного размера на 16 задачах.</p>
    <p>Основная настройка Adam использует 1000 шагов на источнике и 200 при адаптации. Размер мини-батча до 128, при 20 на класс используется вся поддержка. Начальные скорости обучения для головы 0,02, банка 0,01, адресов и маршрутов 0,1.</p>
    <div class="paper">{validation_table(main)}</div>
    <p>Отдельный поиск после наблюдения за переобучением выбрал {aux["id"]} ({number(aux["pct"],4)} %). Он не меняет основной результат.</p>
    <div class="paper">{validation_table(other)}</div></details>
    <details><summary>Лимит подбора для контролей</summary>
    <p>Четыре значения на метод, каждое проверено на одинаковых 36 сочетаниях задачи, банка и поддержки. Приведены скорость обучения и средняя точность на validation. Для случайной библиотеки вместо скорости варьировали множитель масштаба.</p>
    <div class="paper">{control_validation(root)}</div></details></section>'''


def exploration_section(d):
    depth=d["depth"]
    body=[]
    for key,z in depth.items():
        if key=="contrasts":continue
        body.append([key.replace("-mixed"," · смесь"),number(z["train"]),number(z["acc"]),
                     number(z["mac"],0),number(z["bits"]["total"]["16"]/16,1)])
    grid=table(["Метод","Поддержка, %","Запросы, %","MAC","Бит при N=16"],body)
    v=depth["contrasts"]["L3 vs L1"]
    dyn=[]
    for name,row in d["dynamics"].items():
        dyn.append([name.upper(),*[number(row[n]["train"],1)+" / "+number(row[n]["acc"],1) for n in ("10","50","200")]])
    kinetics=table(["Вариант","10 шагов","50 шагов","200 шагов"],dyn)
    return f'''<section id="extensions"><div class="eyebrow">Разведочный опыт на CPU · только train</div>
    <h2>Динамика адаптации и первый опыт с L3</h2>
    <p>Внутри исходных категорий CIFAR библиотека учится на 0–7 и проверяется на 8–11. Это отдельная серия на ранее использованных данных. Её результаты не входят в основную оценку переноса.</p>
    <div class="duo"><div class="paper"><h3>Динамика на W64 L4</h3>{kinetics}
    <p class="caption">Поддержка / запросы, %. Три банка, один повтор. Расхождение кривых мотивировало отдельный поиск на validation.</p></div>
    <div class="paper"><h3>Четыре стадии в блоке</h3>{grid}
    <p class="caption">Два блока и пять банков × три поддержки. N=16 показывает долю стоимости на задачу. Смешанная форма разрешает 2→1→2 внутри каждой половины блока.</p></div></div>
    <p>L3 хранит упорядоченную пару ссылок на определения L2. Между сравниваемыми схемами число стадий одинаково. Разность L3 − L1 составила {signed(v["mean"])} п.п. при 95% ДИ {ci(v)}. Интервал охватывает ноль.</p></section>'''
