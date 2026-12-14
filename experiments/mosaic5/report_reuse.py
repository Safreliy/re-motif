"""Recompute direct and nested occurrences from the packed hard maps."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import struct
from zipfile import ZipFile

from report_parts import table,number as fmt


class Reader:
    def __init__(self,raw):
        self.bits="".join(f"{x:08b}" for x in raw)
        self.pos=0

    def read(self,n):
        self.pos+=n
        return int(self.bits[self.pos-n:self.pos],2)


def components(stream):
    magic,width,flags,n=struct.unpack_from("<4sHBB",stream)
    assert magic==b"MB51" and not flags & 96
    body=Reader(stream[8:8+23*n])
    ports=[(i,[]) for i in range(16)]
    for component in range(16,16+n):
        outputs=body.read(1)+1
        for _ in range(outputs):
            children=[]
            for j in range(2):
                source=body.read(5)
                assert ports[source][0]<component
                children.append(source)
                body.read(39)
            ports.append((component,children))
    return width,bool(flags&16),ports


def verify(records,archives):
    """Independent check of each deployed type's address counts, by exact bank hash."""
    banks={r["signature"]:r for r in records}
    expected={k:{t["type_id"]:t for t in r["components"]} for k,r in banks.items()}
    counts=defaultdict(Counter)
    visited=Counter()
    for path in archives:
        with ZipFile(path) as z:
            for row in json.loads(z.read("index.json")):
                sig=row["bank"]
                if sig not in banks:
                    continue
                m=row["meta"]
                if m["method"]!=banks[sig]["method"] or m["k"]!=banks[sig]["k"]:
                    continue
                raw,task=[z.read(row[k]+"."+k) for k in ("bank","task")]
                assert sha256(raw).hexdigest()==sig and sha256(task).hexdigest()==row["task"]
                assert task[5:21]==bytes.fromhex(sig)[:16]
                w,pyr,ports=components(raw)
                assert set(expected[sig])=={t for t,c in ports if c}
                calls=Reader(task[21:]);n=(len(ports)-1).bit_length()
                grids=defaultdict(set)
                for slot in range(6*w*4):
                    port=calls.read(n)
                    side="16" if pyr and slot<8*w else "8"
                    stack=[(port,"direct")]
                    while stack:
                        address,usage=stack.pop()
                        kind,children=ports[address]
                        if children:
                            c=counts[sig,kind]
                            c[usage]+=1
                            c[side]+=1
                            c[m["task"],side]+=1
                            c[m["task"],usage]+=1
                            grids[kind].add(side)
                            stack.extend((child,"nested") for child in children)
                for kind,sides in grids.items():
                    c=counts[sig,kind]
                    c["maps"]+=1
                    c["both_grids"]+=len(sides)==2
                    c[m["task"]]+=1
                visited[sig]+=1
    for sig,r in banks.items():
        assert visited[sig]==r["maps"] and r["source_match"]
        for kind,t in expected[sig].items():
            c=counts[sig,kind]
            for key in ("direct","nested","maps","both_grids"):
                assert c[key]==t[key],(key,c,t)
            for side in ("8","16"):
                assert c[side]==t["grid"].get(side,0),(side,c,t)
            for name in r["tasks"]:
                assert c[name]==t["tasks"].get(name,0)
                if "by_task" in t:
                    info=t["by_task"].get(name,{})
                    for usage in ("direct","nested"):
                        assert c[name,usage]==info.get(usage,0)
                    for side in ("8","16"):
                        assert c[name,side]==info.get("grid",{}).get(side,0)
    return sum(visited.values())


def pilots(path):
    groups=defaultdict(Counter)
    for line in path.read_text().splitlines():
        r=json.loads(line)
        group=groups[r["bank"],r["kind"],r["generation"]]
        for key in ("calls","changed","gained","lost","n"):
            group[r["usage"],key]+=r[key]
    rows=[]
    for (bank,kind,gen),q in sorted(groups.items()):
        cells=[f"{bank} · T{kind}",str(gen)]
        for usage in ("direct","nested"):
            assert q[usage,"n"]==4500
            calls=q[usage,"calls"]
            delta=q[usage,"gained"]-q[usage,"lost"]
            cells.extend([fmt(calls,0),fmt(q[usage,"changed"],0),fmt(delta,0,True) if calls else "—"])
        rows.append(cells)
    assert len(rows)==8
    return f'''<h3>Какие типы меняли ответ на валидации</h3>
    <p>В a27 у каждого из восьми определений заменяли вызовы выбранным предком при неизменных остальных параметрах. В таблице изменения относительно исходного прогноза. Знак плюс означает, что после замены верных ответов стало больше. На тип приходится по 4 500 решений, две категории и три поддержки одного банка.</p>
    {table(["Банк · тип","Поколение","Прямые","Смен","Δ верных","Вложенные","Смен","Δ верных"],rows)}
    <p class="small">У банков 0, 1 и 2 было соответственно 4, 1 и 3 определения. Второе поколение дало 2, 0 и 1 из них. Прямые обращения были у всех восьми, суммарно 4 177 вызовов. При их замене точность выросла у трёх типов, снизилась у пяти. Только три типа имели вложенные вызовы, всего 1 372. В банке 0 замена T16 стоила одного верного ответа, замена T17 прибавила два. В банке 2 замена T16 изменила 15 ответов при нулевой разности числа верных. У пяти остальных вложенных вызовов не было, поэтому их эффект обозначен прочерком. Это описательная проверка без повторной адаптации.</p>'''


def render(records,pilot,runs=None,source=None):
    rows=[]
    for r in sorted(records,key=lambda r:(r["method"],r["seed"])):
        label="Локально" if r["method"].startswith("local") else "Связи"
        if not r["components"]:
            rows.append([f'{label} · {r["seed"]}',"Нет типов",*(["—"]*9)])
        for comp in r["components"]:
            rows.append([f'{label} · {r["seed"]}',"T"+str(comp["type_id"]),str(comp["generation"]),
                         fmt(comp["source_direct"],0),fmt(comp["source_nested"],0),
                         fmt(comp["direct"],0),fmt(comp["nested"],0),fmt(comp["grid"].get("16",0),0),
                         fmt(comp["grid"].get("8",0),0),f'{comp["both_grids"]}/{r["maps"]}',
                         f'{sum(x>0 for x in comp["tasks"].values())}/{len(r["tasks"])}'])
    active=[t for r in records if r["method"]=="frequency" for t in r["components"]]
    return f'''<section class="section" id="reuse"><p class="eyebrow">Один банк · разные задачи</p>
        <h2>Где повторяются типы</h2>
        <p class="lead">В пяти пространственных банках принято {len(active)} составных типов. Из них {sum(t["nested"]>0 for t in active)} участвовали во вложенных обращениях на переносе, а {sum(t["both_grids"]>0 for t in active)} встретились на обеих сетках хотя бы в одной карте.</p>
        <p>Считаем назначения маршрута, до тиражирования по пространству и входным каналам группы. Два обращения внутри одного вызова учтены отдельно. Суммы включают карты восьми категорий CIFAR-100 и одной задачи CIFAR-10, по три поддержки на задачу. Это подсчёт повторов одного и того же банка по SHA-256. Точности разных наборов здесь не объединяются.</p>
        {table(["Ветвь · банк","Тип","Поколение","Прямые до","Вложенные до","Прямые после","Вложенные после","16×16","8×8","Обе сетки, карт","Задач"],rows)}
        <p class="small">«До» относится к десяти исходным картам. «После» и разбивка по сеткам относятся к переносу K100. В двух последних столбцах числитель показывает число карт или задач с вызовами, знаменатель — число доступных. Идентификаторы типов локальны для банка. Банк с тем же номером в другой ветви обучался отдельно.</p>
        {lifetime(records,source) if source else ""}
        <p class="note"><b>Ограничение статического контроля</b>На каждую топологию пришлось по 120 оценок у базы и роста. У базы в каждой четвёрке заявок совпадали пары правок одного родителя. Всего получилось 60 различных действий у базы против 120 у роста. Совпадение проверено по адресам правок и раздельно по потерям, точности и числу замен. Статический поиск на источнике был уже, хотя бюджет оценок одинаков. При переносе одинаковы число шагов и правило выбора карты.</p>
        {lineage(runs) if runs else ""}
        {pilots(pilot)}
    </section>'''


def lineage(runs):
    """Independently validate all acceptances using saved source-hold CE."""
    rows=[]
    for file in sorted((runs/"b50").glob("s_*frequency_*.json")):
        bank=json.loads(file.read_bytes())
        label=("Связи" if bank["spatial"] else "Локально")+f' · {bank["bank"]}'
        ports=[f'T{i}' for i in range(16)]
        definitions=[]
        for generation in bank["lineage"]:
            entries=[]
            n_ok=0
            trials=generation["trials"]
            assert len(trials)==12
            for stage in range(3):
                choices=[t for t in trials if t["stage"]==stage]
                for t in choices:
                    gain=t["previous"]["ce"]-t["ce"]-generation["price"]*t["bits"]
                    assert abs(gain-t["gain"])<1e-12
                winner=max(choices,key=lambda t:t["gain"])
                for t in choices:
                    eligible=t["gain"]>0
                    n_ok+=eligible
                    assert t["accepted"]==(eligible and winner is t)
                    if not t["accepted"]:
                        continue
                    for composite in t["defs"]:
                        name=f'T{16+len(definitions)}'
                        calls=[]
                        for output in composite:
                            calls.append(" + ".join(ports[p[0]] for p in output))
                        entries.append(name+" ← "+", ".join(calls))
                        definitions.append(composite)
                        ports.extend(f'{name}.{i}' for i in range(len(composite)))
            assert generation["definitions"]==definitions
            wins=len(generation["accepted"])
            rows.append([label,str(generation["generation"]),str(n_ok),str(wins),str(len(trials)-wins),
                         fmt(generation["before"]["ce"],6),fmt(generation["after"]["ce"],6),
                         "<br>".join(entries) if entries else "—"])
    return f'''<details class="ciGrid"><summary>Родословные и отклонённые заявки на исходных задачах</summary>
    <p>На каждом из двух раундов банк получал 12 заявок тремя группами по четыре. В группе принималась одна лучшая заявка с положительным снижением потерь после штрафа за размер. Поэтому среди отклонённых встречаются и улучшения. CE измерена на отложенной части десяти исходных задач до и после раунда.</p>
    {table(["Ветвь · банк","Раунд","Положительных","Принято","Отклонено","CE до","CE после","Новые типы ← вызовы"],rows)}
    <p class="small">Знак плюс обозначает слияние двух дочерних вызовов с весами и изменёнными привязками. Через запятую перечислены выходы. Цифра после точки указывает порт вложенного типа. Когда в первом раунде не было победителя, в следующем можно было проверить новую пару из родителя и потомка за полную суммарную цену. Статические ветви имели те же 12 попыток в раунде с заменой портов внутри базовой библиотеки.</p></details>'''


def lifetime(records,source):
    rows=[]
    for key,title in [("spatial_growth","Связи"),("local_growth","Изоляция")]:
        b=source[key]
        for gen in (1,2):
            raw=b["generation"+str(gen)]
            refs=[c for r in records if ("local" in r["method"])==(key=="local_growth")
                  for c in r["components"] if c["generation"]==gen]
            assert len(refs)==raw["accepted"]
            active=sum(c["maps"]>0 for c in refs)
            calls=sum(c["direct"] for c in refs)
            nested=sum(c["nested"] for c in refs)
            phase=[]
            for point in ("source","prior"):
                v=raw[point]
                phase.append(f'{v["used"]} · {fmt(v["direct_calls"],0)} / {fmt(v["nested_calls"],0)}')
            phase.append(f'{active} · {fmt(calls,0)} / {fmt(nested,0)}')
            rows.append([title+" · "+str(gen),str(raw["accepted"]),*phase])
    return f'''<h3>От принятия до переноса</h3>
      <p>В каждой ячейке после числа активных типов приведены прямые и вложенные вызовы. На источнике учитываются десять карт на банк, на старте одна усреднённая, после адаптации 27. Числа вызовов на разных этапах поэтому нельзя сравнивать без учёта числа карт.</p>
      {table(["Ветвь · поколение","Создано","Конец обучения банка","Стартовая карта","После адаптации"],rows)}
      <p>У пространственного банка 1 и локального банка 0 второе поколение отклонено полностью. В остальных случаях счётчик активности отличает запись в словаре от фактического обращения. У статической библиотеки во всех банках только 16 примитивов. Приняты две правки маршрутов без создания типов. В пространственном банке 4 заменили порт 15 на 14 в 470 слотах, в локальном банке 3 заменили 1 на 4 в 510 слотах.</p>'''
