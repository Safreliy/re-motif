"""Validation-only extensions kept outside the frozen confirmatory contrasts."""
from itertools import product
from report_base import KEYS,table,number,signed
from report_results import ci
from export_replay import read


def shapes():
    for w,l in product((64,128,256),(8,16)):
        yield f"cifar/{w}x{l}/hl",f"CIFAR · {w}×{l}"
    yield "mnist/64x8/hl","MNIST · 64×8"
    yield "fashion/64x8/hl","Fashion · 64×8"


def check_delta(x,y,d):
    if abs(x-y-d["mean"])>1e-8 or not d["lo"]<=d["mean"]<=d["hi"]:
        raise ValueError("Invalid summary contrast")


def effect(d):
    return signed(d["mean"])+" "+ci(d)


def rms_panel(d):
    if len(d)!=32:raise ValueError("Missing shape")
    rows=[]
    replacement=[]
    for key,label in shapes():
        m=d[key]
        v=m["pct"]
        delta=m["shared_minus"]
        for k,t in delta.items():
            check_delta(v["shared"],v[k],t)
        rows.append([label,number(v["own"]),number(v["random_bank"]),effect(delta["random_bank"]),
                     number(v["rms"]),effect(delta["rms"])])
        replacement.append([label,*[effect(delta[k]) for k in ("rms_defs","random_defs","cycled")]])
    base=table(["Задача","HL, %","Случ. ×0,5, %","HL − случайная","RMS, %","HL − RMS"],rows)
    changes=table(["Задача","Замена строк с RMS","Замена определений","Сдвиг второй стадии"],replacement)
    return f"""<details><summary>Как масштаб случайных весов меняет оценку переноса HL</summary>
    <p>Валидационная проверка после основной серии. Библиотека CIFAR 64×8 обучена на категориях 0–11. На категориях 12–15 дали по 20 примеров каждого класса, а на MNIST и Fashion по 50. Для каждой формы три банка и три поддержки. Карта и голова в каждом контроле адаптируются заново.</p>
    <div class="paper">{base}</div>
    <p>В обоих случайных контролях заменены строки и определения. В первом начальные веса умножены на 0,5. В RMS длина каждой случайной строки согласована с обученной строкой. На цифрах и одежде большая разница с первым контролем сокращается после согласования норм. Для HL − RMS все восемь номинальных интервалов содержат ноль. Это ограничивает вывод о пользе конкретных направлений весов и определений.</p>
    <div class="paper">{changes}</div>
    <p class="caption">Вторая таблица показывает HL минус контроль. Либо заменены только строки при сохранении длин, либо только определения, либо циклически сдвинуты ссылки на вторую стадию. Разности в п.п. с парными номинальными 95% интервалами. В каждом из двух доменов с десятью классами одна задача. Сравнения описательные.</p></details>"""


def scale_panel(d):
    rows=[]
    for key,label in shapes():
        cell=d["cells"][key]
        a=cell["accuracy"]
        base=a["direct_rms/own"]
        fixed=a["headless/own"]
        vs_train=cell["contrasts"]["headless/own minus direct_rms/own"]
        check_delta(fixed,base,vs_train)
        delta=cell["contrasts"]["headless/own minus headless/rms_defs"]
        check_delta(fixed,a["headless/rms_defs"],delta)
        if "scale" in a:
            transfer=cell["contrasts"]["direct_rms/own minus scale"]
            check_delta(base,a["scale"],transfer)
            ref=effect(transfer)
        else:ref="—"
        bits=cell["discrete_cost"]["16"]["total"]
        rows.append([label,number(base),ref,number(fixed),effect(vs_train),effect(delta),number(bits,0)])
    grid=table(["Задача","Перенос, %","Перенос − новая","Фикс., %","Фикс. − обуч.","Фикс. − RMS","Бит · 16"],rows)
    return f"""<details><summary>Перенос библиотеки в другую форму и отказ от обучаемой головы</summary>
    <p>На валидации сравнили перенос HL из 64×8 с новой библиотекой, обученной на тех же исходных задачах специально под целевую форму. Для этого подготовили 60 новых библиотек за {number(d["source_steps"],0)} обновлений. В первых двух сравниваемых моделях обучалась голова. Прочерк означает отсутствие отдельного обучения источника.</p>
    <div class="paper">{grid}</div>
    <p>Для пяти новых форм CIFAR все интервалы «перенос − новая» содержат ноль. Они допускают разницы в несколько пунктов. На цифрах и одежде фиксированное чтение заметно уступило обучаемому по номинальным интервалам. В столбце «Фикс.» при переносе меняются только дискретные решения. Последний контраст сравнивает этот режим с заменой строк банка при тех же нормах и исходных определениях, тоже с фиксированным чтением. Биты включают всю программу при 16 задачах с фиксированным чтением. Интервалы номинальные парные, 95 %, в п.п. Три банка, три поддержки, 20 примеров на класс в CIFAR и по 50 на цифрах и одежде.</p></details>"""


def validation_panels(root):
    panels=[]
    for name,render in (("direct-rms-results.json",rms_panel),("scale-val-results.json",scale_panel),
                        ("discrete-val-results.json",discrete_panel),("idx-bank-results.json",idx_panel)):
        if (root/name).is_file():panels.append(render(read(root/name)))
    path=root.parent/"address-val"/"summary.json"
    if path.is_file():
        exact=read(path.with_name("precision.json"))
        for part,n,ties in ((exact,100000,3),(exact["support"],20000,0)):
            stats=part["stats"]
            if (stats["checked_examples"],stats["exact_ties"])!=(n,ties) or any(
                    stats[mode+"_non_tie_errors"] for mode in ("dense","numpy","fp64")):
                raise ValueError("Unexpected ternary decoder disagreement")
        if [case["train_id"] for case in exact["cases"]]!=[7465]:
            raise ValueError("Unexpected ternary example")
        panels.append(address_panel(read(path)))
    signal=root.parent/"signal-val"
    if (signal/"cosine.json").is_file():panels.append(signal_panel(signal))
    residual=root.parent/"residual-val"/"summary.json"
    if residual.is_file():panels.append(residual_panel(read(residual)))
    search=root.parent/"polish"/"summary.json"
    order=root.parent/"route-order"/"summary.json"
    if search.is_file():panels.append(route_search(read(search),read(order) if order.is_file() else None))
    return "".join(panels)


def precise(d,adjusted=False):
    suffix="_adj" if adjusted else ""
    return "["+number(d["lo"+suffix],3)+"; "+number(d["hi"+suffix],3)+"]"


def address_panel(d):
    m=d["methods"]
    delta=d["contrasts"]["hl_l0-direct_ternary"]
    check_delta(m["hl_l0"]["query"]["mean"],m["direct_ternary"]["query"]["mean"],delta)
    rows=[]
    for kind,label in (("fp32","FP32"),("l0","Адрес L0"),("ternary","Троичная"),("fixed","Суммы групп")):
        row=[label]
        for stem in ("hl","direct"):
            rec=m[stem+"_"+kind]
            row.extend([number(rec["query"]["mean"],3),number(rec["cost"]["16"]["total"],0)])
        rows.append(row)
    grid=table(["Чтение","HL, %","HL, бит","Прямое, %","Прямое, бит"],rows)
    n=sum(d["verified_dense_predictions"].values())
    errors=len(d["sparse_differences"])
    return f"""<details><summary>Адреса L0 или троичное чтение без промежуточных слоёв</summary>
    <p>Валидация CIFAR на категориях 12–15, 10 инициализаций × 5 поддержек по 20 примеров на класс. Вход 8×8, по 200 шагов на полной поддержке для обучаемых вариантов. HL меняет маршруты и адреса в восьми блоках. Прямое чтение сразу получает 64 входа. Размещение оценено для 16 задач.</p>
    <div class="paper">{grid}</div>
    <p>У 325 коэффициентов и смещений есть три обучаемых представления. Можно хранить сами числа, адреса 32 скаляров банка с множителем ⅛ или значения из множества {{−⅛, 0, ⅛}}. В последней строке суммируются фиксированные группы. Во время адаптации дискретных вариантов логиты выбора и состояние Adam остаются вещественными.</p>
    <p>HL с адресами L0 минус прямая троичная голова {number(delta["mean"],3)} п.п. с номинальным 95% интервалом {precise(delta)}. После поправки на 13 сравнений {precise(delta,True)}. Преимущество большего графа не показано. При повторе плотного расчёта совпали все {number(n,0)} ответов на поддержке и запросах, разреженного — {number(n-errors,0)}.</p>
    <p>В 120 000 ответах прямой троичной головы три точные ничьи на запросах, на поддержке их нет. Вне ничьих расхождений нет. Единственное расхождение здесь относится к прямой троичной голове, категория 14, seed 206, повтор 0, train ID 7465. По исходным целым пикселям классы 2 и 98 дают равные логиты, первым идёт правильный класс 2. Плотный FP32 выбрал 98 с отрывом 1,04 × 10⁻⁷, NumPy выбрал 2 с отрывом 1,49 × 10⁻⁷. Замена ответа уменьшила бы разность HL L0 минус троичная голова на 0,001 п.п. Основной тест ID 4892 разобран отдельно.</p></details>"""


def check_interval(c,family,shape):
    from statistics import variance
    from math import sqrt
    from stats import t_critical
    margins=[c["margins"][k] for k in ("task","seed","rep")]
    df=min(n for n in shape if n>1)-1
    if c["df"]!=df or tuple(map(len,margins))!=shape:
        raise ValueError("Invalid crossed design")
    if any(abs(sum(x)/len(x)-c["mean"])>1e-8 for x in margins):
        raise ValueError("Inconsistent marginal means")
    se=sqrt(sum(variance(x)/len(x) for x in margins if len(x)>1))
    for suffix,m in (("",1),("_adj",family)):
        width=t_critical(df,.05/m)*se
        if max(abs(c[k+suffix]-c["mean"]-sign*width) for k,sign in (("lo",-1),("hi",1)))>1e-8:
            raise ValueError("Incorrect confidence interval")


def discrete_panel(d):
    cases=[]
    overall=[]
    below=covered=0
    direction=[]
    direct={}
    if len(d)!=12:raise ValueError("Incomplete discrete validation")
    for w,l,n in product((64,256),(8,16),(5,20,100)):
        label=f"{w}×{l} · {n}"
        case=d[f"{w}x{l}/{n}"]
        scores=case["mean_pct"]
        paired=case["paired_pp"]
        if len(paired)!=20:raise ValueError("Missing contrast")
        if scores["own/hl"]!=scores["shared/hl"]:raise ValueError("Repeated HL differs")
        below+=int(scores["own/hl"]<scores["head"])
        covered+=sum(c["lo_adj"]<=0<=c["hi_adj"] for c in paired.values())
        direction.append(paired["rms-shared/hl"]["mean"])
        means=[]
        contrasts=[]
        hier={}
        def add(key,name,value):
            c=paired[key]
            check_interval(c,240,(4,3,3))
            check_delta(value,0,c)
            contrasts.append([name,number(value,3),precise(c),precise(c,True)])
        for code,title in (("own","Своя"),("shared","Общая HL"),("rms","Случайная RMS")):
            a,b,c,h=[scores[code+"/"+k] for k in KEYS]
            means.append([title,*[number(x,3) for x in (a,b,c,h)]])
            hier[code]=(h+c-a-b)/2
            for key,text,x in (("hl-ff","4−1",h-a),("hl-fl","4−2",h-b),("hl-hf","4−3",h-c),
                               ("interaction","4−3−2+1",h-c-b+a),("hierarchy","Иерархия",hier[code]),
                               ("hl-head","4−голова",h-scores["head"])):
                add(code+"/"+key,title+" · "+text,x)
        add("rms-shared/hierarchy","RMS − общая · иерархия",hier["rms"]-hier["shared"])
        add("rms-shared/hl","RMS − общая · HL",scores["rms/hl"]-scores["shared/hl"])
        if direct.setdefault((w,n),scores["head"])!=scores["head"]:
            raise ValueError("Head reused across depths has different accuracy")
        head_bits=256+16*(40+32*5*(w+1))
        hl_bits=case["bits"]["hl"]["16"]
        if hl_bits!=1408+16*(40+5*w*l):raise ValueError("Incorrect HL package size")
        overall.append([label,number(scores["head"],3),number(head_bits,0),
                        number(scores["own/hl"],3),number(hl_bits,0),
                        number(paired["own/hl-head"]["mean"],3),precise(paired["own/hl-head"]),
                        precise(paired["own/hl-head"],True)])
        for count in ("1","16","100"):
            means.append(["Бит · N="+count,*[number(case["bits"][k][count],0) for k in KEYS]])
        cases.append(f'<details><summary>{label} на класс</summary><div class="paper">'+
                     table(["Библиотека","1 · FF","2 · FL","3 · HF","4 · HL"],means)+
                     table(["Контраст","п.п.","95%","95% ×240"],contrasts)+'</div></details>')
    overview=table(["Форма · меток","Голова, %","Голова, бит · 16","HL, %","HL, бит · 16","HL − голова","95%","95% ×240"],overall)
    return f"""<details><summary>Только дискретная адаптация · 12 условий и 240 парных сравнений</summary>
    <p>CIFAR, валидация 12–15. Для всех форм использованы исходные библиотеки 64×8. Четыре метода адаптируют адреса и доступные им маршруты с фиксированным чтением. Контроль обучает прямую голову FP32 на тех же входах. Три инициализации, три поддержки и по 200 шагов. При одной ширине и одном бюджете обе глубины сравниваются с одной и той же прямой головой. Задачи, банки и запросы также повторяются. Поэтому 12 знаков разности зависимы.</p>
    <div class="paper">{overview}</div>
    <p>Полная цена в битах для N = 16 задач одной формы рассчитана по полям формата. Эти валидационные наборы не упаковывали. В обоих случаях общий заголовок занимает 256 бит, пять ID классов занимают по 40 бит на задачу. В HL добавляются 1 024 общих бита банка и 128 бит определений L2. На задачу нужны 3 бита адреса и 2 бита маршрута на каждое из W × L мест. Правило чтения задано флагом заголовка, дополнительных весов нет. Итого 1 408 + 16 × (40 + 5WL).</p>
    <p>У прямой FP32-головы нет банка, определений или маршрутов. С учётом пяти смещений цена равна 256 + 16 × (40 + 32 × 5 × (W + 1)). Для W = 64 формат NMH проверен упаковкой на отдельной серии. Для W = 256 это расчёт с той же длиной заголовка и входной сеткой 16×16.</p>
    <p>В {below} из 12 условий точечная оценка HL ниже прямой головы. При замене направлений строк HL разность RMS минус общая библиотека составила от {number(min(direction),3)} до {number(max(direction),3)} п.п. После поправки ноль входит в {covered} из 240 интервалов. При двух степенях свободы и такой поправке интервалы широки. Равенство точности не установлено.</p>
    <p>Выше HL со своей библиотекой. Внутри каждой формы показаны точности в процентах, размеры и парные разности. Общая библиотека взята от HL. В RMS заменены направления её строк при сохранении норм и определений. Для HL своя и общая библиотека совпадают, результат учтён один раз. Повторно использованы 72 группы с фиксированным чтением и 9 групп прямой головы. На 1 161 новую группу пришлось 232 200 обновлений. Эффект иерархии равен (3+4−1−2)/2. Интервалы номинальные и с поправкой Бонферрони на все 240 сравнений. Условия не отбирались для теста.</p>
    {''.join(cases)}</details>"""


def idx_panel(d):
    variants=("hl","rms_defs","random_defs","rms")
    cells=[]
    detail=[]
    for key,label in (("mnist","MNIST"),("fashion","Fashion")):
        data=d[key]
        score=data["mean_pct"]
        pairs=data["paired_pp"]
        if len(pairs)!=16:raise ValueError("Incomplete IDX validation")
        rows=[]
        def add(code,text,value):
            delta=pairs[code]
            check_interval(delta,32,(1,10,5))
            check_delta(value,0,delta)
            rows.append([text,number(value,3),precise(delta),precise(delta,True)])
        for mode,name in (("fixed","Фикс."),("trained","Обуч.")):
            vals=[score[mode+"/"+v] for v in variants]
            a,b,c,r=vals
            cells.append([label,name,*[number(x,3) for x in vals],number(data["bits"][mode],0)])
            for contrast,text,value in (("hl-rms","A−D",a-r),("hl-rms_defs","A−B",a-b),
                                        ("hl-random_defs","A−C",a-c),("bank","Строки",(a+c-b-r)/2),
                                        ("definitions","Определения",(a+b-c-r)/2),
                                        ("interaction","Взаимодействие",a-b-c+r)):
                add(mode+"/"+contrast,name+" · "+text,value)
        for v,letter in zip(variants,"ABCD"):
            add("fixed-trained/"+v,"Фикс. − обуч. · "+letter,score["fixed/"+v]-score["trained/"+v])
        detail.append("<h4>"+label+"</h4>"+table(["Контраст","п.п.","95%","95% ×32"],rows))
    grid=table(["Домен","Чтение","A, %","B, %","C, %","D, %","Бит · 1 задача"],cells)
    return f"""<details><summary>Перенос CIFAR на цифры и одежду · раздельно строки банка и определения</summary>
    <p>Дополнительная валидация HL 64×8. Библиотеки CIFAR 200–209, пять поддержек по 50 изображений на класс и 200 шагов адаптации. Для каждой головы A сохраняет всю библиотеку, B заменяет направления строк при тех же нормах, C заменяет определения, D делает обе замены. Во время адаптации библиотека заморожена.</p>
    <div class="paper">{grid}</div>
    <p>При исходной библиотеке A фиксированное чтение уступило обучаемому на 18,710 п.п. на MNIST и на 19,075 п.п. на Fashion. В обоих случаях интервал с поправкой исключает ноль. Всего обучаемое чтение выше фиксированного по семи из восьми интервалов после поправки. Исключение — вариант D на MNIST. В остальных 24 сравнениях, включая строки банка, определения и их взаимодействие, интервалы с поправкой содержат ноль.</p>
    <p>Эффект строк (A+C−B−D)/2, эффект определений (A+B−C−D)/2, взаимодействие A−B−C+D. Интервалы по инициализациям и поддержкам при фиксированных запросах домена. Поправка Бонферрони охватывает 32 контраста. Часть поддержек и запросы совпадают с предыдущими проверками норм. Результаты серий не объединялись.</p>
    <div class="paper">{''.join(detail)}</div></details>"""


def signal_panel(folder):
    import numpy as np
    from stats import interval
    signal=read(folder/"summary.json")
    d=read(folder/"cosine.json")
    methods=signal["methods"]
    rows=[]
    for code in ("d0","d1","d2","d4","d8","mix"):
        m=methods[code]
        rows.append([code,number(m["support"]["mean"],3),number(m["query"]["mean"],3)])
    scores=table(["Модель","Поддержка, %","Запросы, %"],rows)
    rows=[]
    for comparator in ("d8","d0"):
        c=signal["contrasts"]["mix-"+comparator]
        check_delta(methods["mix"]["query"]["mean"],methods[comparator]["query"]["mean"],c)
        rows.append(["mix − "+comparator,number(c["mean"],3),precise(c),precise(c,True)])
    gaps=table(["На запросах","п.п.","95%","95% ×6"],rows)
    records=sorted(d["records"],key=lambda r:(r["task"],r["seed"],r["rep"]))
    expected=list(product(range(12,16),range(200,210),range(5)))
    if [(r["task"],r["seed"],r["rep"]) for r in records]!=expected:
        raise ValueError("Incomplete branch diagnostics")
    rows=[]
    for sample,label in (("support","Поддержка"),("query","Запросы")):
        summary=d["summary"][sample]
        for r in records:
            v=r[sample]
            if v["zero_either"] or abs(v["disagreement"]-v["independent"]-v["delta"])>1e-8:
                raise ValueError("Invalid branch geometry")
        for key in ("cosine","disagreement","independent","delta"):
            calc=interval(np.array([r[sample][key] for r in records]).reshape(4,10,5))
            if any(abs(calc[k]-summary[key][k])>1e-8 for k in ("mean","lo","hi")):
                raise ValueError("Branch interval mismatch")
        def with_ci(k):
            return number(summary[k]["mean"],3)+" "+precise(summary[k])
        rows.append([label,with_ci("cosine"),number(summary["disagreement"]["mean"],3),
                     number(summary["independent"]["mean"],3),with_ci("delta")])
    geometry=table(["Выборка","Косинус · 95%","Различны, %","Ожидание, %","Избыток, п.п. · 95%"],rows)
    return f"""<details><summary>Обход восьми блоков HL · когда вклады ветвей направлены в разные стороны</summary>
    <p>Валидация CIFAR 12–15, десять банков и пять поддержек по 20 изображений на класс. d0 обучает голову на входе x, d1–d8 пропускают его через указанное число блоков. В mix одна голова получает (x + h₈)/√2. Для d0 и d8 взяты уже обученные контроли предыдущей серии с адресным чтением в варианте FP32.</p>
    <div class="paper">{scores}{gaps}</div>
    <p>Добавление обхода подняло точность относительно d8 на поддержке. На отложенных запросах оба интервала для разности содержат ноль, в том числе до поправки на шесть сравнений.</p>
    <div class="paper">{geometry}</div>
    <p>У каждой из 200 карт по 100 изображений поддержки и 500 запросов. Для каждого изображения из вкладов xW/√2 и h₈W/√2 вычли среднее по пяти классам отдельно для каждой ветви. Косинус измерен без смещения. Для прогноза класса каждой ветви вернули общее смещение. Это части одной обученной mix, отдельно обученная d0 имеет другие веса.</p>
    <p>При независимости прогнозов ожидание расхождения равно 1 − Σ pₓ(k)pₕ(k). Частоты брали отдельно на каждой карте и выборке. Из фактической доли расхождений вычитали ожидание до усреднения. Вклады частично компенсируют друг друга. Избыток разногласий сам по себе не доказывает прирост точности. Интервалы геометрии описательные, без поправки за последующий анализ.</p></details>"""


def residual_panel(d):
    if d["steps"]!=50000 or d["packets"]!=500:
        raise ValueError("Incomplete residual validation")
    rows=[]
    contrasts=[]
    for mode,name in (("fp32","FP32"),("fixed","Фикс.")):
        cells=d["methods"][mode]
        for code in ("d0","d8","mix","layer","rms"):
            x=cells[code]
            rows.append([name,code,number(x["support"]["mean"],3),number(x["query"]["mean"],3),
                         *[number(x["cost"][n]["total"],0) for n in ("1","16","100")]])
            if code=="layer":continue
            c=d["contrasts"][mode+"_layer-"+code]
            check_delta(cells["layer"]["query"]["mean"],x["query"]["mean"],c)
            check_interval(c,8,(4,10,5))
            contrasts.append([name,"layer − "+code,number(c["mean"],3),precise(c),precise(c,True)])
    scores=table(["Чтение","Вариант","Поддержка, %","Запросы, %","Бит · 1","Бит · 16","Бит · 100"],rows)
    pairs=table(["Чтение","Сравнение","п.п.","95%","95% ×8"],contrasts)
    return f"""<details><summary>Обход каждого блока HL при двух способах чтения</summary>
    <p>Вариант layer складывает вход каждого блока с выходом и делит сумму на √2. Вариант rms повторяет это правило со случайными направлениями строк и исходными нормами и определениями L2. Для сравнения d0 читает вход напрямую, d8 использует восемь обычных блоков, mix складывает ветви только перед головой.</p>
    <div class="paper">{scores}{pairs}</div>
    <p>Относительно d8 послойное смешивание дало +0,207 п.п. с FP32 и +0,503 п.п. с фиксированным чтением. Все восемь скорректированных интервалов содержат ноль.</p>
    <p>Валидация CIFAR 12–15, десять замороженных банков и пять поддержек по 20 изображений на класс. Контрасты на запросах, поправка Бонферрони на восемь сравнений. Фиксированное чтение суммирует каналы по остатку от деления на пять с нормировкой на корень размера группы. Его прямой вариант d0 детерминирован. Повторяющиеся ответы этой модели не дают новых независимых наблюдений.</p>
    <p>Взяты ранее рассчитанные d0, d8 и mix с головой FP32, а также d0 и d8 с фиксированным чтением. Пять новых условий потребовали 50 000 групповых шагов CPU. Послойное сложение не увеличивает пакет, но требует ещё 512 сложений и 512 умножений на пример и временного вектора в 256 байт. При разреженном исполнении число расхождений составило {number(len(d["sparse_differences"]),0)} из {number(d["replayed"],0)} ответов с учётом обоих наборов.</p></details>"""


def route_search(d,order):
    scores=[]
    gaps=[]
    for method in ("fl","hl"):
        cells=d["methods"][method]["means"]
        for key,label in (("base","Старт"),("ste16","STE"),("uniform16","Равномерно")):
            m=cells[key]
            scores.append([method.upper(),label,number(m["support_ce"],4),number(m["support"],3),
                           number(m["query_ce"],4),number(m["query"],3),number(m.get("accepted",0))])
        c=d["contrasts"][method+"_ste16-uniform16"]["query"]
        check_delta(cells["ste16"]["query"],cells["uniform16"]["query"],c)
        check_interval(c,2,(4,5,3))
        gaps.append([method.upper(),number(c["mean"],3),precise(c),precise(c,True)])
    means=table(["Карта","Поиск","CE поддержки","Поддержка, %","CE запросов","Запросы, %","Принято"],scores)
    paired=table(["Карта","STE − равномерно, п.п.","95%","95% ×2"],gaps)
    follow=""
    if order:
        rows=[]
        for method,n in product(("fl","hl"),(1,4,16,64)):
            cols=[method.upper(),n]
            changes=order["methods"][method]["changes"]
            base=changes["random"+str(n)]["query"]
            cols.append(number(base,3))
            for side in ("min","max"):
                key=side+str(n)
                c=order["contrasts"][method+"_"+key]
                check_delta(changes[key]["query"],base,c)
                check_interval(c,16,(4,5,3))
                cols.extend([number(c["mean"],3),precise(c),precise(c,True)])
            rows.append(cols)
        grid=table(["Карта","Замен","Случ. − старт","Мин. − случ.","95%","95% ×16","Макс. − случ.","95%","95% ×16"],rows)
        follow=f"""<h4>Одновременные замены без повторного поиска</h4>
        <p>На тех же исходных картах один раз задали по одной альтернативе каждой позиции. По градиенту на поддержке выбрали позиции с минимальным или максимальным прогнозом изменения CE. Все связи группы меняли одновременно. Случайный порядок использует те же альтернативы. Показано изменение точности на запросах в п.п. и поправка на 16 сравнений. Здесь {order['gradients']} вычислений градиента и {number(order['modifications'],0)} модификаций карт.</p>
        <div class="paper">{grid}</div>
        <p>При замене 64 связей из 512 у HL позиции с максимальным прогнозом роста CE дали −3,870 п.п. относительно старта, случайные позиции −1,383 п.п. Разность −2,487 п.п. с номинальным 95% интервалом [−7,284; +2,311]. Все 16 интервалов с поправкой включают ноль.</p>"""
    return f"""<details><summary>Помогает ли градиент выбирать замены маршрутов после обучения</summary>
    <p>На валидации CIFAR 12–15 взяли 120 исходных карт FL и HL без штрафа за размер. Пять банков, три поддержки по 20 примеров на класс. На каждом из 16 шагов проверяли три альтернативы второй связи в 16 позициях. Позиции выбирали по градиенту STE или равномерно. Принимали одну лучшую замену, только если она снижала перекрёстную энтропию (CE) на поддержке. Банк, определения, адреса элементов и голова оставались неизменными.</p>
    <div class="paper">{means}{paired}</div>
    <p>На HL после поиска STE относительно старта поддержка прибавила 5,27 п.п., на запросах разность составила +0,233 п.п. с описательным интервалом [−0,881; +1,348]. Класс изменился у 21,46% запросов. После 16 итераций ни на FL, ни на HL преимущество перед равномерным выбором не установлено.</p>
    <p>«Принято» — среднее число замен на карту. Парный контраст относится к точности на запросах после 16 шагов. Для каждого способа по 768 испытаний на карту. Всего {number(d["total"]["trials"],0)} проверок замен, принято {number(d["total"]["accepted"],0)}. STE дополнительно потребовал {number(d["total"]["gradients"],0)} вычислений градиента. Шагов Adam здесь нет.</p>{follow}</details>"""
