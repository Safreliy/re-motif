"""Price exact streams from frozen archive pairs and cross-check matched estimates."""
import argparse
from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from statistics import mean
import struct
import sys
import zipfile
import zlib

from report_parts import table, number as fmt, DOCS
from report_results import DOMAINS, NAMES

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.mosaic4 import codec as nm4

METHODS={
    "frequency":"spatial_growth","static":"spatial_static",
    "local_frequency":"local_growth","local_static":"local_static",
    "frequency_modal":"spatial_growth","static_modal":"spatial_static",
    "frequency_free":"free","frequency_discrete":"discrete","frequency_randomize":"randomize",
}
ORDER=["spatial_growth","spatial_static","local_growth","local_static","fixed","randomize","discrete","free",
       "iv_grow","iv_static","linear_q4","cnn","cnn_aug"]


def unpacked_bits(data):
    return 8*(4+len(zlib.decompress(data[4:]))) if data else 0


def nm4_field_bits(v):
    buf=bytearray()
    nm4._put(buf,v)
    return 8*len(buf)


def measure(bank,task,row):
    b,t=8*len(bank),8*len(task)
    budget=row["budget"]
    assert (b,t)==(budget["bank"],budget["task"])
    head=budget["head"]
    if budget.get("format")=="NM4":
        sb,st=unpacked_bits(bank),unpacked_bits(task)
        data=nm4.unpack(task,numpy=True)
        defs=routes=weights=private=0
        if bank:
            shared=nm4.unpack(bank,numpy=True)
            assert data["library"]==sha256(bank).digest()
            weights=shared["w"].nbytes*8
            defs=nm4_field_bits(shared["lib"])
            routes=nm4_field_bits(data["map"])
            assert head==data["head"].nbytes*8
        elif data["kind"]=="cnn":
            private=sum(w.nbytes for w in data["weights"].values())*8-head
        else:
            assert data["kind"]=="linear_q4"
            assert head==8*sum(data[k].nbytes for k in ("q4","scale","bias"))
        header=sb+st-defs-routes-weights-private-head
        mac=budget["mac"]
        bz,tz=b,t
        free=False
    else:
        assert bank[:4]==b"MB51" and task[:4]==b"MT51"
        assert task[5:21]==sha256(bank).digest()[:16]
        w,flags,n=struct.unpack_from("<HBB",bank,4)
        c=task[4]
        assert head==(4*w+1)*c*32
        spatial,pyramid,free=bool(flags&1),bool(flags&16),bool(flags&32)
        # Padded dense convolution cost. The isolated first two pyramid layers
        # process 64 independent 2x2 tiles, each with a 3x3 kernel.
        patch=3072*w
        body=(2*256*9+4*64*(9 if spatial else 1) if pyramid else 6*64*(9 if spatial else 1))
        mac=patch+body*w*w+4*w*c
        defs=budget["defs"]
        routes=budget["routes"]
        assert routes in (4*6*w*4,4*6*w*5)
        assert (defs>0)==bool(n)
        weights=budget["weights"]
        private=budget.get("private_weights",0)
        if free:
            weights,private=0,private+weights
        header=8*(8+21)
        sb,st=b,t
        bz,tz=budget["zlib_bank"],budget["zlib_task"]
    assert min(header,weights,private,defs,routes,head)>=0
    assert sb+st==header+weights+private+defs+routes+head
    out=dict(shared=0 if free else b,personal=t+b if free else t,
             defs=defs,weights=weights,private=private,head=head,routes=routes,header=header,
             mac=mac)
    for n in (1,16,100):
        out["bits"+str(n)]=out["personal"]+out["shared"]/n
        out["raw"+str(n)]=st+sb/(1 if free else n)
        out["z"+str(n)]=tz+bz/(1 if free else n)
        assert out["bits"+str(n)]==budget["total"][str(n)]
    return out


def collect(archives,runs=None,split="test",k=100):
    records=defaultdict(dict)
    shared={}
    for path in archives:
        with zipfile.ZipFile(path) as src:
            for row in json.loads(src.read("index.json")):
                m=row["meta"]
                assert m["split"]==split and m["k"]==k
                method=METHODS.get(m["method"],m["method"])
                domain="c10" if m["task"]=="c10all" else "c100"
                cell=m["task"],m["bank"],m["support"]
                pair=[src.read(row[k]+"."+k) for k in ("bank","task")]
                assert all(sha256(raw).hexdigest()==row[k] for raw,k in zip(pair,("bank","task")))
                v=measure(*pair,row)
                if v["shared"]:
                    key=method,m["bank"]
                    assert shared.setdefault(key,row["bank"])==row["bank"],key
                v["fit_s"]=m["fit_s"]
                if "inference_s" in m:
                    v["infer_us"]=m["inference_s"]*1e6/m["n"]
                v["acc"]=100*m["correct"]/m["n"]
                v["peak"]=m["peak_bytes"]/2**20
                if "images" in m:
                    v["images"]=m["images"]
                if runs and "source" in m:
                    origin=(runs/m["source"]).with_suffix(".json")
                    if method.startswith("iv_"):
                        origin=(DOCS.parent/"mosaic4"/"raw"/m["source"]).with_suffix(".json")
                    log=json.loads(origin.read_bytes())
                    v["source_s"]=log.get("fit_s",log.get("seconds"))
                    assert v["source_s"]>0
                group=records[domain,method]
                assert cell not in group
                group[cell]=v
    return records


def aggregate(records):
    out=defaultdict(dict)
    for (domain,method),group in sorted(records.items()):
        ref=next(iter(group.values()))
        assert all(row.keys()==ref.keys() for row in group.values())
        costs={k:mean(v[k] for v in group.values()) for k in ref}
        costs["cells"]=len(group)
        out[domain][method]=costs
    return out


def additional(archives,runs):
    out={}
    for key,k in (("K20",20),("K500",500),("full",0)):
        names=[p for p in archives if p.stem.startswith(f"t{k:03d}")]
        raw=collect(names,runs,"test",k)
        if raw:
            out[key]=aggregate(raw)
        if key=="full" and raw:
            subset={pair:{cell:v for cell,v in group.items() if cell[0] in ("c12","c15","c19")}
                    for pair,group in raw.items() if pair[0]=="c100"}
            out.setdefault("K500",{}).update(aggregate(subset))
    return out


def check(stats,report):
    for d in DOMAINS:
        assert set(report[d])==set(ORDER)
        for key,row in report[d].items():
            method=stats[d]["methods"][key]
            assert row["cells"]==method["cells"]
            assert abs(row["acc"]-method["mean"])<1e-6,(d,key)
        for spatial in ("spatial","local"):
            a,b=[report[d][spatial+"_"+k] for k in ("growth","static")]
            assert a["mac"]==b["mac"] and a["head"]==b["head"]
            assert a["bits16"]>=b["bits16"]


def threshold(source,adapt,baseline):
    """Least integer count of deployments which amortizes measured training time."""
    from fractions import Fraction as exact
    from math import ceil
    gap=exact(baseline)-exact(adapt)
    if gap<0 or gap==0 and source>0:
        return None
    return max(1,ceil(exact(source)/gap)) if gap else 1


def training_time(report):
    rows=[]
    for domain,title in DOMAINS.items():
        methods=report[domain]
        baseline=methods["cnn_aug"]["fit_s"]
        for k,label in [("spatial_static","База"),("spatial_growth","Рост")]:
            v=methods[k]
            shared=v["source_s"]
            own=v["fit_s"]
            n=threshold(shared,own,baseline)
            def at(i):
                return fmt(shared/i+own,5) if i else "—"
            rows.append([title,label,fmt(shared,5),fmt(own,5),fmt(baseline,5),
                         str(n) if n else "Нет",at(n-1) if n else "—",at(n)])
    c=report["c10"]
    diff=1000*(c["spatial_static"]["source_s"]/33+c["spatial_static"]["fit_s"]-c["cnn_aug"]["fit_s"])
    return f'''<h3>Когда затраты на обучение V сравняются с CNN с аугментацией?</h3>
    <p>Для одного и того же банка время обучения в расчёте на задачу равно <b>Tобщ / N + Tадапт</b>. У CNN каждый раз оплачивается обучение с нуля. В таблице дано минимальное целое N, при котором Tобщ / N + Tадапт ≤ TCNN. Использованы средние измеренные времена до округления. Последние два столбца проверяют границу.</p>
    {table(["Набор","V","Tобщ, с","Tадапт, с","TCNN, с","Мин. N","V при N−1, с","V при N, с"],rows)}
    <p class="small">Оценка чувствительна к времени отдельных запусков. В CIFAR-10 при N = 33 база V дольше CNN с аугментацией всего на {fmt(diff,1)} мс. Это расчёт для серии одинаковых по затратам задач с повторным использованием одного банка. Реально проверены восемь задач CIFAR-100 и одна CIFAR-10. Поддержки и повторы обучения не прибавляют новых задач. Для K100 взяли только fit_s. Запуск процесса, вывод, запись файлов и общий поиск архитектуры исключены. Значение N = 34 получено расчётом. Если использовать время задания seconds с выводом и записью, для CIFAR-10 с ростом порог сдвигается до N = 35. При N = 34 до пересечения не хватает 6,99 мс. См. <a href="experiments/mosaic5/model_time.py">model_time.py</a> и model_time.json в том же каталоге. Сходное время обучения не означает одинаковую точность. Критерий экономии битов оценивается отдельно.</p>'''


def domain_budget(domain,methods):
    rows=[]
    details=[]
    costs=[]
    keys=[k for k in ORDER if k in methods]
    for key in keys:
        row=methods[key]
        label=escape(NAMES.get(key,key))
        rows.append([label,fmt(row["acc"],3)+"%",*[fmt(row[k],0) for k in ("shared","personal","bits1","bits16","bits100","z16")]])
        details.append([label,*[fmt(row[k],0) for k in ("weights","defs","routes","private","head","header","raw16")]])
        costs.append([label,fmt(row["mac"]/1e6,4),fmt(row["source_s"],2) if "source_s" in row else "—",
                      fmt(row["fit_s"],3),fmt(row["fit_s"]+row.get("source_s",0)/16,3),fmt(row["infer_us"],2) if "infer_us" in row else "—",
                      fmt(row["peak"],0),fmt(row["images"],0) if "images" in row else "—"])
    a,b=methods["spatial_growth"],methods["spatial_static"]
    local=methods["local_growth"]
    comparison=f'''<p>В пространственной ветви роста на {fmt((a["mac"]/local["mac"]-1)*100,1)}% больше MAC, чем при отключённых связях. Измеренная адаптация заняла в среднем {fmt(a["fit_s"],3)} против {fmt(local["fit_s"],3)} с. В изолированной ветви каждый патч обрабатывается отдельно на первых двух уровнях. Глубина одинакова, форма пакетных вычислений различается.</p>'''
    if "cnn_aug" in methods:
        cnn=methods["cnn_aug"]
        comparison+=f'''<p>В сравнении с CNN с аугментацией разность точности для пространственного роста равна {fmt(a["acc"]-cnn["acc"],3,True)} п.п. При N = 16 на задачу приходится {fmt(100*a["bits16"]/cnn["bits16"],2)}% от числа бит этой CNN. Отношение числа MAC составляет {fmt(a["mac"]/cnn["mac"],2)}. Архитектуры и режимы обучения различаются, сравнение описательное.</p>'''
    return f'''<article><h3>{DOMAINS[domain]}</h3>
      <p>При 16 задачах рост меняет стоимость модели с {fmt(b["bits16"],1)} до {fmt(a["bits16"],1)} бита на задачу, на {fmt((a["bits16"]/b["bits16"]-1)*100,2,True)}%. Число операций собственно свёрток и головы совпадает.</p>
      {comparison}
      {table(["Модель","Top-1","Общие","Личные","N = 1","N = 16","N = 100","zlib · 16"],rows,[0,1])}
      <details><summary>Состав потоков до сжатия, бит</summary>
      {table(["Модель","Общие веса","Определения","Карта","Свои веса","Голова","Служебные","Без сжатия · 16"],details,[0,1])}
      <p class="small">Голова учтена отдельно от остальных весов. Для IV размер карты и библиотеки включает структурные поля. Служебная часть охватывает заголовки, идентификаторы, привязку карты к словарю и оставшиеся поля формата. Значения в составе даны для одной модели. В правом столбце общий поток распределён на 16 задач.</p></details>
      <details><summary>Вычисления и время на RTX 5070 Ti</summary>
      {table(["Модель","Млн MAC","Банк, с","Адаптация, с","Всего · N = 16, с","Вывод, мкс/кадр","Пик, МиБ","Показов"],costs,[0,1])}
      <p class="small">Среднее время обучения одного банка вынесено отдельно. Для N = 16 к времени адаптации добавлена 1/16 времени обучения банка, если оно требовалось. Расходы на общий поиск архитектуры сюда не входят. Для IV сохранено исходное время из журналов IV. У производных контролей исходный банк тот же. Показана средняя длительность оценки всех тестовых кадров, делённая на их число, включая вычисление ядер в каждом батче. Это пропускная способность пакетного режима. Пик по счётчику PyTorch включает уже размещённые тензоры. Прочерк означает отсутствие этапа или отдельного измерения.</p></details>
    </article>'''


def amortization(report):
    options="".join(f'<option value="{d}">{DOMAINS[d]}</option>' for d in report)
    names=[key for key in ORDER if all(key in methods for methods in report.values())]
    items="".join(f'<div class="costRow" data-cost="{key}"><span>{NAMES[key]}</span><div><i></i><i></i></div><b></b></div>' for key in names)
    return f"""<div class="lab">
    <div class="chartsTop"><label>Набор <select id="costDomain">{options}</select></label>
    <label><span id="costN"></span> <input type="range" id="costSlider" min="1" max="100" value="16"></label>
    <span class="legend"><i></i>Общая доля <i></i>Личная часть</span></div>
    <div id="bitPlots">{items}</div>
    <p class="small">Битов на задачу с округлением до единицы. <span id="costDiff"></span></p>
    </div>"""


def render(report,control=None):
    return f'''<section class="section" id="budget"><p class="eyebrow">Стоимость переноса · K100</p>
      <h2>Сколько стоит следующая задача</h2>
      <p class="lead">Один словарь обслуживает N задач. Каждая добавляет карту и голову. Число бит на задачу равно личным битам плюс одна N-я часть общего потока. Это расчёт при тиражировании задач с данным числом классов.</p>
      <p>Цены получены из реальных файлов и усреднены по всем ячейкам. Столбцы N используют основной формат каждой модели. Для V это полные FP32 и упакованные номера портов. У контролей IV, линейного классификатора и CNN исходный NM4 уже использует zlib. Последний столбец применяет то же сжатие и к V. Байты контейнера ZIP, журнал и состояние оптимизатора в модель не входят.</p>
      {amortization(report)}
      {training_time(report)}
      {"".join(domain_budget(d,report[d]) for d in DOMAINS if d in report)}
      <p>В V повторно используем словарь только при побайтовом совпадении в пределах банка. Для каждой карты считаем личный поток плюс долю её банка. Затем усредняем полученные стоимости. Другие поддержки и банки — повторные испытания, поэтому они не увеличивают N. При перестановке весов примитивов 4 608 бит переносим в личный поток. У свободного графа каждый вызов получает отдельные скаляры, общность остаётся по позициям. Весь граф оплачивается заново. После выбора карты за 160 шагов ему даны ещё 160 шагов по свободным весам, по 20 480 показов на каждом этапе. В журналах указано суммарное время этапов.</p>
      {free_timing(control) if control else ""}
      <p class="small">Один MAC означает умножение с накоплением. Считаем плотные свёртки, включая нули на границах, и линейную голову. У IV — скалярные рёбра развёрнутой программы и голова. Нормализация, нелинейности, индексирование, сборка ядра и движение памяти не входят в MAC. Поэтому время изолированной модели может возрасти даже при меньшем числе операций.</p>
    </section>'''


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archives",type=Path,nargs="+")
    parser.add_argument("--runs",type=Path)
    parser.add_argument("--additional",action="store_true")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--split",choices=["test","validation"],default="test")
    args=parser.parse_args()
    report=(additional(args.archives,args.runs) if args.additional else aggregate(collect(args.archives,args.runs,args.split)))
    args.output.write_text(json.dumps(report,indent=2)+"\n")
    print({key:len(rows) for key,rows in report.items()})


def free_timing(control):
    assert sum(r["matched"] for r in control["K100"].values())==135
    rows=[]
    for label in ("K100","K20","K500","full"):
        for d,title in DOMAINS.items():
            if d not in control.get(label,{}):
                continue
            v=control[label][d]
            measured,estimated=v["measured"],v["estimated"]
            def value(field):
                return fmt(estimated[field]/v["matched"],3) if estimated and v["matched"] else "—"
            rows.append([title,"Весь train" if label=="full" else label,
                         f'{v["matched"]}/{v["n"]}',str(measured["steps_per_stage"]),
                         fmt(measured["examples_per_stage"],0),fmt(measured["free_total_s"]/v["n"],3),
                         value("stage1_proxy_frequency_s"),value("stage2_residual_s"),
                         str(estimated["negative_residuals"]) if estimated else "—"])
    return f'''<details class="ciGrid"><summary>Время двух этапов свободного графа</summary>
        <p>В журнале измерено только суммарное время двух этапов. Разбивка времени является оценкой. Для K100 удалось сопоставить все 135 пар, из них 120 на CIFAR-100 и 15 на CIFAR-10. Для раздельной оценки взято время парной ветви роста, у которой совпали первая карта, старт, примеры и аугментации. Из полного времени свободной сети вычитаем эту оценку. Отрицательные остатки означают шум измерения, их не обнуляли. Для сравнения с графиком приводятся секунды на одну адаптацию. Полное время усреднено по всем ячейкам, оценки двух этапов только по совпавшим.</p>
        {table(["Домен","Поддержка","Совпало","Шагов на этап","Показов на этап","Всего, с","Карта ≈ с","Веса ≈ с","Остаток < 0"],rows)}
        </details>'''
