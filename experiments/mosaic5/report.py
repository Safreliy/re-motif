"""Build a self-contained Russian report, with no network dependency."""
from argparse import ArgumentParser
from html import escape
import json
from pathlib import Path

from report_parts import DOCS, bars, design, diagnostics, illustration, number, precision, protocol, table
import report_research

SRC=Path(__file__).resolve().parent


def read(name):
    return (SRC/("report_"+name)).read_text()


def data_literal(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")


def validation(rank):
    lines=[]
    for r in rank:
        a,b=r["static"],r["growth"]
        assert abs(r["delta"]-(b["hard"]-a["hard"]))<1e-6
        assert abs(r["mean"]-(b["hard"]+a["hard"])/2)<1e-6
        for t in a,b:
            assert abs(t["hard"]-100*t["correct"]/t["n"])<1e-6
        lines.append([escape(r["plan"]),escape(r["pair"][1]),number(a["hard"],3),number(b["hard"],3),
                      number(r["mean"],3),number(r["delta"],3,True),number(r["changed"],0),number(r["mean_fit_s"],3)])
    return f'''<section id="selection" class="section"><p class="eyebrow">Выбор по валидации · CIFAR-100</p>
      <h2>Рейтинг пар</h2>
      <p class="lead">Сначала вычисляем среднюю точность двух ветвей, затем выбираем конфигурацию. Выигрыш самого роста остаётся отдельной величиной. Поэтому первая строка по среднему может проиграть другой строке по разности.</p>
      {table(["План","Вариант роста","База, %","Рост, %","Среднее, %","Δ, п.п.","Разные ответы","Адаптация, с"],lines,[0])}
      <p class="small">В каждой паре использованы одни и те же две категории, три банка и три поддержки. По 13 500 решений на ветвь. Время — среднее записанного этапа. При повторном использовании контрольной точки a24 и a27 оно включает только завершающие 40 шагов. Идентификатор варианта совпадает с журналом. ST — жёсткий выбор в прямом проходе, aug — аугментации, early и late — раннее и позднее размещение типов.</p>
    </section>'''


def preview(rank):
    r=rank[0]
    a,b=r["static"],r["growth"]
    return dict(status="Валидация · до открытия теста",title="Что изменили связи между патчами",
        lead="Новые графы различают расположение одинаковых патчей. На двух проверочных категориях зависимость от вложенных типов удаётся усилить, но точность при этом может снизиться. Главный перенос ещё не оценён.",
        metrics=[("483 / 1 500","смен решений при перестановке внутри четверти в p06"),("0 / 1 500","смен у локального контроля на тех же кадрах"),("3072","значения RGB с ненулевым градиентом у узла перед чтением")],
        body=f'''<section id="results" class="section">
          <p class="eyebrow">Промежуточный результат · только validation</p>
          <h2>Разные ответы при близкой точности</h2>
          <div class="split big">
            <div><p class="lead">У лидирующей пары в этой сводке рост изменил {number(r["changed"],0)} из {number(a["n"],0)} ответов. Разница в числе верных решений — {number(b["correct"]-a["correct"],0,True)}. Это результат на двух категориях, использованных для выбора архитектуры.</p>
            <p class="note">Основные критерии проверяются отдельно на восьми других категориях CIFAR-100 и на CIFAR-10. В этой версии отчёта нет результатов по официальному тесту.</p></div>
            <div class="vbars"><div class="labTitle">Точность на валидации <span>{escape(r["plan"])}</span></div>
            {bars([("База",a["hard"],"gray"),("Рост",b["hard"],"")],digits=3)}
            <p class="small">Разность {number(r["delta"],3,True)} п.п. Ветви получили одинаковые поддержки. Средняя точность пары {number(r["mean"],3)}%.</p></div>
          </div></section>''')


def build(args):
    trace=json.loads(args.trace.read_bytes())
    rank=json.loads(args.rank.read_bytes())
    diag=diagnostics()
    if args.stats:
        assert trace["split"]=="test"
        import report_results
        top=report_results.render(args,trace)
    else:
        assert trace["split"]=="validation"
        top=preview(rank)
    nav=[("results","Результаты"),("design","Устройство"),("mechanism","Проверки"),("trace","Модель"),
         ("history","Гипотезы"),("selection","Выбор"),("precision","Хранение"),("protocol","Методика")]
    if args.stats:
        nav=(nav[:4]+[("errors","Ошибки"),("reuse","Повторы")]+nav[4:6]+
             [("confirmation","Контроль"),("budget","Цена"),("precision","Хранение"),("resources","RTX"),
              ("protocol","Методика"),("replication","Сверка")])
    links=''.join(f'<a href="#{k}">{label}</a>' for k,label in nav)
    metrics=''.join(f'<article><b>{v}</b><span>{label}</span></article>' for v,label in top["metrics"])
    scripts="\n".join(read(name+".js") for name in ("model","paths","view","mechanism"))
    styles=(SRC/"report.css").read_text()+"\n"+read("page.css")+top.get("css","")
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>Neural Mosaic V · Пространственная иерархия</title>
<style>{styles}</style></head><body>
<header class="top"><nav class="nav" aria-label="Разделы отчёта"><a class="brand" href="#start">NM / V</a><button id="menu" aria-expanded="false" aria-controls="links">Разделы ↓</button><div id="links">{links}</div></nav></header>
<main id="start">
<div class="hero"><div class="section"><div><p class="eyebrow">Neural Mosaic V &nbsp; / &nbsp; {top["status"]}</p>
<h1>{top["title"]}</h1><p>{top["lead"]}</p><a href="#trace" class="jump">Исследовать модель</a></div>
{illustration(diag)}</div></div>
<div class="mastStats"><div>{metrics}</div></div>
{top["body"]}
{design()}
{read("mechanism.html")}
{read("trace.html")}
{top.get("errors","")}
{top.get("lineage","")}
{report_research.render(args.runs)}
{validation(rank)}
{top.get("confirmation","")}
{top.get("budget","")}
{precision()}
{top.get("resources","")}
{protocol()}
{top.get("audit","")}
</main>
<footer><div class="section"><p><b>Neural Mosaic V</b> · re-motif · исходная ревизия 9c40b96b</p>
<p>Код находится в experiments/mosaic5/, протокол, журналы и архивы моделей — в docs/mosaic5/. Визуализации и вычисления работают без сети. Ссылки на публикации открываются отдельно.</p>
<p><a href="#start">Вернуться к началу ↑</a></p></div></footer>
<script>
{scripts}
const tracePayload={data_literal(trace)};
const reader=mosaicReader(tracePayload);
mechanism({data_literal(diag)});
document.getElementById('expandHistory').onclick=function(){{
  const panels=Array.from(document.querySelectorAll('.timeline details'));
  const expand=panels.some(p=>!p.open);
  panels.forEach(p=>p.open=expand);
  this.textContent=expand?'Свернуть всё':'Раскрыть всё';
}};
const navLinks=[...document.querySelectorAll('.nav div a')];
function menu(value){{
  document.getElementById('links').classList.toggle('expanded',value);
  const button=document.getElementById('menu');
  button.setAttribute('aria-expanded',value);
  button.textContent=value?'Закрыть ×':'Разделы ↓';
}}
document.getElementById('menu').onclick=()=>menu(!document.getElementById('links').classList.contains('expanded'));
document.querySelector('.nav').querySelectorAll('a').forEach(a=>a.onclick=()=>menu(false));
document.addEventListener('keydown',e=>{{if(e.key==='Escape') menu(false)}});
function indicate(){{
  const current=navLinks.filter(a=>document.querySelector(a.hash).getBoundingClientRect().top<=150)
    .sort((a,b)=>document.querySelector(b.hash).getBoundingClientRect().top-document.querySelector(a.hash).getBoundingClientRect().top)[0];
  navLinks.forEach(a=>a.classList.toggle('current',current===a));
}}
addEventListener('scroll',indicate,{{passive:true}});
indicate();
{top.get("script","")}
</script></body></html>
'''


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--trace",type=Path,required=True)
    parser.add_argument("--runs",type=Path,default=SRC/"runs")
    parser.add_argument("--rank",type=Path,default=DOCS/"audit_rank.json")
    parser.add_argument("--stats",type=Path)
    parser.add_argument("--extra",type=Path)
    parser.add_argument("--cnn-pairs",type=Path,default=DOCS/"stats_cnn.json")
    parser.add_argument("--extra-budget",type=Path,default=DOCS/"report-extra-budget.json")
    parser.add_argument("--errors",type=Path,default=DOCS/"report-errors.json")
    parser.add_argument("--confirmation",type=Path,default=DOCS/"audit_confirmation.json")
    parser.add_argument("--manifest",type=Path,default=DOCS/"codec"/"manifest.json")
    parser.add_argument("--js-check",type=Path,default=DOCS/"report-js.json")
    parser.add_argument("--lifetime",type=Path,default=SRC/"growth_lifetime_b50.json")
    parser.add_argument("--reuse",type=Path,default=SRC/"growth_archive_t100m.json")
    parser.add_argument("--individual",type=Path,default=SRC/"growth_individual_a27.jsonl")
    parser.add_argument("--free-audit",type=Path,default=DOCS/"audit_free.json")
    parser.add_argument("--budget",type=Path,default=DOCS/"report-budget.json")
    parser.add_argument("--ledger",type=Path,default=SRC/"runs"/"ledger.json")
    parser.add_argument("--monitor",nargs="+",type=Path,default=[SRC/"runs"/"monitor_25228.json"])
    parser.add_argument("--output",type=Path,default=SRC.parents[1]/"REPORT-MOSAIC-5.html")
    args=parser.parse_args()
    html=build(args)
    args.output.write_text(html,encoding="utf-8")
    print(args.output,len(html.encode("utf-8")),"bytes")
