"""Generate the descriptive audit of within-layer repeated calls for six B pairs."""
import argparse
from pathlib import Path
from statistics import geometric_mean, mean

if __package__:
    from .lineage import check, summarize
    from .pair_evolution import load, pair
else:
    from lineage import check, summarize
    from pair_evolution import load, pair


def exposure(folder):
    start, dev, rows = load(folder)
    h = summarize(rows)
    check(not h["adaptive"], "only the fixed-schedule B series")
    ports = len(start["routes"][0])
    calls = ports * len(start["routes"])
    steps = [0] + [e["step"] for e in h["events"]] + [dev["step"]]
    durations = [b-a for a,b in zip(steps,steps[1:])]
    states = {r["step"]: r["routes"] for r in rows if r["event"] in ("start","evolution")}
    unique, active, repeats = [], [], []
    for step in steps[:-1]:
        graph = states[step]
        check(all(len(layer) == ports for layer in graph), "ragged route")
        active.append(len(set().union(*graph)))
        unique.append([len(set(layer)) for layer in graph])
        repeats.append(calls-sum(unique[-1]))
    check(repeats == [h["initial_duplicate_calls"]]+[e["duplicate_calls"] for e in h["events"]],
          "duplicate counts disagree")
    weighted = sum(d*n for d,n in zip(durations,repeats))
    return dict(steps=steps, durations=durations, active=active, unique=unique, repeats=repeats,
                pct=100*weighted/(calls*dev["step"]), weighted=weighted, calls=calls)


def series(values):
    return " ".join(map(str,values))


def report(root):
    table, details, bs, rs, ratios = [], [], [], [], []
    for seed in (17,29,43,61,73,89):
        guided, random, fixed = [root/f"{family}_{seed}" for family in ("evo","evo_random","shared")]
        summary = pair(guided, random, fixed)
        b, r = exposure(guided), exposure(random)
        for x in (b,r):
            for key in ("steps","active","calls"):
                check(x[key] == (bs[0] if bs else b)[key], "inconsistent "+key)
            check(x["calls"] == 24 and x["repeats"][0] == 0, "unexpected initial graph")
        bs.append(b)
        rs.append(r)
        bp, rp = summary["guided"]["ppl"], summary["random"]["ppl"]
        ratios.append(bp/rp)
        table.append(f"| {seed} | {series(b['repeats'][1:])} | {series(r['repeats'][1:])} | "
                     f"{b['pct']:.3f}% | {r['pct']:.3f}% | {bp:.3f} | {rp:.3f} | "
                     f"{100*(bp/rp-1):+.3f}% |")
        for step,k,u,v in zip(b["steps"],b["active"],b["unique"],r["unique"]):
            if u != v:
                details.append(f"| {seed} | {step} | {k} | {series(u)} | {series(v)} | "
                               f"{sum(u)} / {sum(v)} |")
    return f"""# B · Повторные адреса внутри слоя

Описательная проверка всех шести пар на dev. Для каждого слоя из числа портов
вычитается число различных адресов. Вызовы одного блока в разных слоях
повторами здесь не считаются. Каждый повтор внутри одного слоя получает
тот же вход и использует те же веса. Все 24 вызова по-прежнему выполняются.

Операции split, split, merge, split, prune, split происходят в конце шагов
{series(b['steps'][1:-1])}. В начале повторов нет. Продолжительности
семи состояний в шагах равны {series(b['durations'])}. Взвешенная доля
равна сумме произведений числа повторов на длительность состояния,
делённой на 24 × {b['steps'][-1]}. Размер батча и длина контекста постоянны.
Глобальное число активных адресов во всех парах совпадает на каждом этапе
и последовательно равно {series(b['active'])}. Физически выделено 8 строк.

| Seed | B после операций | Random после операций | Доля B | Доля Random | PPL B | PPL Random | Δ B / Random |
|---:|---|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

Средняя доля по шести запускам B равна {mean(x['pct'] for x in bs):.3f}%,
по случайным контролям {mean(x['pct'] for x in rs):.3f}%. Геометрическое
среднее парных отношений PPL даёт изменение {100*(geometric_mean(ratios)-1):+.3f}%.
Знак Δ показывает направление изменения PPL, отрицательное значение означает
лучший результат B. Сравнение не изолирует эффект повторов от остальных
изменений карты и весов.

## Где различается число уникальных адресов внутри слоёв

Показаны только состояния с различающимися векторами по слоям 1–6.
Последний столбец суммирует числа различных адресов отдельно по слоям.
Один и тот же адрес может входить в несколько слоёв.

| Seed | После шага | Активно глобально | B по слоям | Random по слоям | Суммы B / Random |
|---:|---:|---:|---|---|---|
{chr(10).join(details)}

Пересчёт из каталога mosaic13 — `python evolution_duplicates.py raw/runs --out EVOLUTION_DUPLICATES.md`.
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = report(args.root)
    if args.out:
        args.out.write_bytes(result.encode("utf8"))
    else:
        print(result, end="")
