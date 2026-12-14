"""Assemble a self-contained Russian report. Only validation records in --pilot mode."""
from html import escape
import argparse
import json
from pathlib import Path
from statistics import mean
from bits import count
from export_replay import logs, read
from report_atlas import atlas_record

from report_base import KEYS, LABEL, number, percent, table

HERE = Path(__file__).resolve().parent
def front(m):
    """A compact image of the actual route IDs. Positions are read left to right."""
    import math
    palette=["#5dd1bf","#97acdc","#ff9482","#ffdc75"]
    cols=min(32,m["W"])
    cells=[]
    for n,r in enumerate(v for row in m["routes"] for v in row):
        cells.append(f'<rect x="{n%cols*16}" y="{n//cols*16}" width="13" height="13" rx="2" fill="{palette[r]}"/>')
    return (f'<svg viewBox="0 0 {cols*16} {math.ceil(len(cells)/cols)*16}" role="img" aria-label="Маршруты">{"".join(cells)}</svg>'
            f'<p class="caption">Карта №4 · {m["title"]} · {m["L"]} × {m["W"]} мест. Слева направо по слоям. '
            'Бирюзовый — шаг слоя, голубой — ближний вход, коралловый и жёлтый — мосты.</p>')


def build(out, *, atlas, phase, nav, before, after, script="", css=""):
    source = lambda name:(HERE/name).read_text(encoding="utf8")
    coded={"K","M","hier","route","train_head","bank","defs","head","bias","indices","routes"}
    records=[{k:v for k,v in m.items() if k not in coded} for m in atlas]
    payload = json.dumps(records, ensure_ascii=False, separators=(",",":"), allow_nan=False).replace("<","\\u003c")
    anchor = "".join(f'<a href="#{key}">{text}</a>' for key,text in nav.items())
    cover = front(next(m for m in atlas if m["method"]=="hl"))
    parts = dict(DATA=payload, STYLE=source("report.css")+css, ATLAS=source("report_binary.js")+"\n"+source("report_head.js")+"\n"+source("report_atlas.js"),
                 BEFORE=before, AFTER=after, PHASE=escape(phase), NAV=anchor, COVER=cover, SCRIPT=script)
    html = source("report_template.html")
    for key,value in parts.items():
        html = html.replace("@@"+key+"@@",value)
    if "@@" in html:
        raise ValueError("Unresolved placeholder")
    out.write_text(html,encoding="utf8",newline="\n")


def pilot(args):
    folder=args.pilot/"p1"
    rows=[r for r in logs(folder) if r.get("model")]
    if any(r["phase"]!="pilot" for r in rows):
        raise ValueError("Wrong phase")
    atlas=[atlas_record(args.data,r,read(folder/"models"/r["model"])) for r in rows]
    def result(dataset,method):
        return mean(r["acc"] for r in rows if r["dataset"]==dataset and r["method"]==method)
    matrix=table(["Вариант","CIFAR · 20","MNIST → Fashion · 50","Fashion → MNIST · 50"],
                 [[LABEL[k],*(percent(result(ds,k)) for ds in ["cifar","fashion","mnist"])] for k in KEYS])
    before=f'''<section id="pilot"><div class="eyebrow">Пилот p1 · только validation</div><h2>Первый перенос</h2>
    <p>Один банк на вариант и одна выборка поддержки. Приведена доля правильных ответов на отложенной части train. CIFAR усреднён по категориям 12–15. Число в заголовке указывает количество размеченных примеров каждого класса при адаптации.</p>
    <div class="paper">{matrix}</div>
    <p>Фиксированные шаги 1, 2, 4 и 8 задают выходы блоков. В вариантах 2 и 4 обучается выбор второго входа. Варианты 3 и 4 хранят определения макросов в общей библиотеке. На новой задаче меняются адреса и линейная голова, банк и определения заморожены.</p></section>'''
    def bits(k):
        d=next(a for a in atlas if a["method"]==k and a["C"]==5)
        b=count(d)
        return [LABEL[k],b["shared"],b["per_task"],*[number(count(d,t)["total"]/t,2) for t in [1,16,100]]]
    cost=table(["Карта","Общие","На карту","N = 1","N = 16","N = 100"],[bits(k) for k in KEYS])
    after=f'''<section id="budget"><h2>Биты на задачу</h2>
    <p>Один и тот же банк на N карт CIFAR. Последние три столбца дают полную стоимость в среднем на карту. N = 16 и 100 — расчёт цены хранения.</p>
    <div class="paper">{cost}</div>
    <p>В общие расходы входят заголовок, форма, правило входа, банк и определения. Расходы на карту включают адреса, маршруты, ID классов и линейную голову.</p></section>'''
    build(args.out,atlas=atlas,phase="Пилот · проверка на validation",nav=dict(pilot="Результаты",atlas="Карта",budget="Биты"),
          before=before,after=after)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--pilot",type=Path)
    modes.add_argument("--operator",type=Path)
    p.add_argument("--official",action="store_true")
    p.add_argument("--damage",type=Path)
    p.add_argument("--contributions",type=Path)
    p.add_argument("--extensions",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.pilot:pilot(args)
    elif args.official:
        from report_main import assemble
        assemble(args,build)
    else:p.error("The frozen report reads official test data. Pass --official after freeze.")
