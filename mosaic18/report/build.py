"""Rebuild the standalone Russian report offline, from mosaic18/."""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
from .ledger import collect, export, read, score
from .paired import audit_results, registration, thresholds
from .ranking import render as ranking
from .selection import budgets, search_costs
from .maps import render
from .chart import charts, gate_history
from .controls import controls, local_pilots, gate_panel, lr_panel, paired_grid, probes, pilot_winners
from .widths import render as widths, controls as width_controls, cross_checks
from .graph import graph_tests, timing
from .selection import render as matched

HEADER = """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Mosaic XVIII · Общие матрицы</title>
<style>
:root{font:17px/1.55 system-ui,sans-serif;color:#132d39;background:#f4f5ef}
body{max-width:1150px;margin:auto;padding:3vw}
header{background:#133746;color:white;padding:4vw;border-radius:12px}
h1{font-size:clamp(2rem,5vw,4rem);line-height:1.05;letter-spacing:-.04em;max-width:19em}
h2{margin:2em 0 .55em;font-size:1.55em;border-top:2px solid;padding-top:.6em}
p{max-width:80ch}nav{display:flex;gap:1.1em;flex-wrap:wrap;padding-top:1em}
a,summary{color:#00635b;font-weight:650}summary{cursor:pointer}
.scroll{overflow:auto;margin:1em 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:.87em}
td,th{text-align:right;padding:.48em .7em;white-space:nowrap;border-bottom:1px solid #cedad4}
th{background:#d7e5df}td:first-child,th:first-child{text-align:left}
tr:hover{background:white}.map span{display:inline-block;text-align:center;min-width:2em;border-radius:4px}
.u1{background:#dce4ec}.u2{background:#87d4bd}.u3{background:#edb77a}
.flow{background:#fff;padding:1.2em;border-left:5px solid #13836f;margin:1em 0}
small{letter-spacing:.08em}details{padding:.55em 0}
@media print{details>*{display:block}.scroll{overflow:visible}table{font-size:8pt}nav{display:none}}
</style><body><header><small>NEURAL MOSAIC XVIII　/　RTX 5070 Ti　/　18.12.2026</small>
<h1>Общие матрицы при равном времени обучения</h1>
<p>Удаётся ли снизить PPL хотя бы на 5% относительно настроенной плотной сети за те же 420 секунд? Более высокая цель — 10%.</p></header>
<nav><a href="#result">Три пары</a><a href="#model">Устройство FFN</a><a href="#dev">Обучение</a><a href="#maps">Карты весов</a></nav>
<h2 id="result">D · Прямая проверка</h2>
<p>Итоговая выборка — повторная проверка sealed15 из XVI/XVII. В ней 128 документов и 690 241 цель. Для выбора рецептов используется dev. Меньшая PPL лучше.</p>"""


def table(headers, rows):
    head = ''.join(f'<th>{escape(label)}</th>' for label in headers)
    body = ''.join('<tr>'+''.join(f'<td>{escape(str(v)) if v is not None else "—"}</td>'
                                  for v in row)+'</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def paired(final):
    if not final.exists():
        return '<p class="flow">Промежуточный отчёт. Результата трёх итоговых пар пока нет.</p>'
    f = read(final)
    if (f["split"], f["docs"], f["tokens_per_fit"], f["bootstrap"]["draws"]) != ("sealed",128,690241,10000):
        raise ValueError("unexpected evaluation design")
    if [r["seed"] for r in f["rows"]] != [180711,180712,180713,"all"]:
        raise ValueError("unexpected seed set")
    delta = f["rows"][-1]["delta_pct"]
    verdict = "Достигнуты обе цели" if delta <= -10 else "Достигнута цель 5%" if delta <= -5 else "Цель 5% не достигнута"
    return (f'<p class="flow"><strong>{delta:+.2f}%</strong> PPL банка относительно dense на sealed15 по трём парам. {verdict} по точечной оценке.</p>'
            + thresholds(f) + table(["Seed","Dense","Банк","Δ PPL, %","95% по документам, %"], [
                [r["seed"], f'{r["ppl_base"]:.3f}', f'{r["ppl_candidate"]:.3f}', f'{r["delta_pct"]:+.2f}',
                 f'{r["lo_pct"]:+.2f} … {r["hi_pct"]:+.2f}'] for r in f["rows"]])
            + f'<p>Выборочное SD эффекта по seed {f["seed_sd_pct"]:.2f} п. п. '
            'PPL = exp(Σ NLL / Σ целей). Итог получен экспоненцированием средней по seed разности потерь на цель. '
            'Для 10 000 перевыборок документов (PCG64, seed 180718) с возвращением индексы общие для всех моделей. '
            'Интервал между процентилями 2,5 и 97,5 условен на обученных весах.</p>')


MODEL = """
<h2 id="model">Что меняется внутри слоя</h2>
<p>В декодере 12 слоёв, размерность 1024, 16 голов внимания. За шаг обрабатываются 16 последовательностей по 512 целей. Длинный запуск даёт 67 108 864 цели. Базовый бюджет — 73 425 920 параметров с допуском 1%, включая 18 874 368 весов FFN.</p>
<div class="flow"><b>x → SiLU(Gx) ⊙ Ux → Qᵢ → D → Pᵢ → y</b><br>
G и U расширяют представление. D возвращает его к 1024 каналам. Опциональный gate умножает y на 2σ(−wᵢᵀx).</div>
<p><b>A · Обучение.</b> На один физический вес приходится одно состояние AdamW. В базовом режиме градиенты от всех обращений складываются. Для проверки отдельного LR банка нужен контроль с отдельным LR частных FFN и сравнение с лучшим общим LR на той же карте.</p>
<p>AdamW с β₁ = 0,9, β₂ = 0,95 и weight decay 0,1. Норма градиента ограничена единицей. После разогрева в течение 5% бюджета LR косинусно снижается до 10% от максимума.</p>
<p><b>B · Локальная специализация.</b> Диагонали Qᵢ и Pᵢ масштабируют вход и выход D. Начальные множители равны единице. Альтернативы включают перестановку входных каналов и добавку BᵢAᵢ ранга до 8 с нулевой начальной Bᵢ. Свёртка в D для каждого слоя потребует хранения развязанных копий, если сохранять все слои одновременно.</p>
<p><b>C · Ширина.</b> В dense у каждого слоя свои 512 каналов. В исходном matrix шесть матриц на роль шириной 1024, со сдвигом 0, 1 и 2 при повторе. В дробном банке каждая роль имеет 48 фрагментов по 128 каналов. Сравнение с развязанными копиями сохраняет активную ширину и увеличивает число уникальных весов при повторном использовании.</p>
"""


def build(root, runs):
    rows = collect(runs)
    out = [HEADER, paired(root/"analysis/final.json"),
           registration(root/"analysis/freeze.json",runs,rows,table,root/"analysis/final.json"), MODEL,
           '<h2 id="dev">Реестр обучения · dev</h2>',
           '<p>Показано синхронизированное время обучения без оценки. Пустой LR группы означает наследование базового значения, если группа есть. У диагностических проб A пропущена скорость, поскольку из времени вычтены шаги с пробами. Строки partial ещё без итоговой PPL.</p>']
    out.append('<details><summary>Все запуски и параметры обучения</summary>')
    out.append(table(["ID","Модель","Seed","LR","FFN","Лок.","Шаг","Секунды","Целей/с","PPL","Статус"],[
        [r["run"],r["variant"],r["seed"],r["lr"],r["ffn_lr"],r["local_lr"],r["steps"],
         round(r["seconds"],2),round(r["tok_s"]) if r["tok_s"] else None,
         round(r["dev_ppl"],3) if r["dev_ppl"] else None,r["status"]] for r in rows]))
    out.append("</details>")
    out.append(search_costs(root/"analysis/search.csv",rows,table))
    points, maps = [], {}
    for r in rows:
        folder = runs/r["run"]
        for file in sorted(folder.glob("dev_[0-9]*.json"), key=lambda p:int(p.stem[4:])):
            dev = read(file)
            points.append([folder.name,int(file.stem[4:]),dev["tokens"],round(score(dev),3)])
        if (folder/"ffn.json").exists():
            info = read(folder/"ffn.json")
            if "maps" in info:
                key = str(info["maps"])
                maps.setdefault(key, (info,[]))[1].append(folder.name)
    out.append(ranking(runs,rows,table,budgets(root/"analysis/selection.csv",rows),root/"long_runs.csv"))
    out.append(controls(runs,rows,table))
    out.append(lr_panel(runs,rows,table))
    out.append(paired_grid(rows,table))
    out.append(pilot_winners(runs,rows,table))
    out.append(probes(runs,rows,table))
    out.append(widths(runs,rows,table))
    out.append(width_controls(runs,rows,table))
    out.append(local_pilots(runs,rows,table))
    out.append(cross_checks(runs,rows,table))
    out.append(gate_panel(runs,rows,table))
    out.append(gate_history(runs,rows,root/'long_b_640.csv'))
    out.append(charts(rows,points))
    out.append(matched(root/"analysis/selection.csv", rows, table))
    if points:
        out.append('<details><summary>Промежуточные оценки dev</summary>'
                   + table(["ID","Шаг","Целей dev","PPL"],points)+'</details>')
    if maps:
        out.append('<h2 id="maps">Физические ссылки из ffn.json</h2>')
        for info, names in maps.values():
            out.append(render(info, ', '.join(names)))
    else:
        out[0] = out[0].replace('<a href="#maps">Карты весов</a>', '')
    out.append(graph_tests(runs,table))
    out.append(timing(root,table))
    out.append(audit_results(runs,root/"analysis/final.json"))
    export(rows, root/"runs.csv")
    (root/"REPORT-MOSAIC-18.html").write_text(''.join(out)+'</body></html>\n',encoding="utf-8")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--runs", type=Path)
    a = p.parse_args()
    build(a.root, a.runs or a.root/"runs")
