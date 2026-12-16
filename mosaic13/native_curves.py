"""Reproduce six-seed dev curves and leave-one-pair-out diagnostics."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .pair_native import read, require
else:
    from pair_native import read, require


SEEDS = (17,29,43,61,73,89)
KINDS = ("shared","dense","independent","narrow","tied")
STEPS = tuple(range(512,4097,512))


def collect(root):
    common = None
    losses = np.empty((len(SEEDS),len(KINDS),len(STEPS)))
    for i,seed in enumerate(SEEDS):
        for j,kind in enumerate(KINDS):
            folder = root/f"{kind}_{seed}"
            run = read(folder)
            events = [json.loads(s) for s in (folder/"metrics.jsonl").read_text(
                encoding="utf-8-sig").splitlines()]
            require([r["step"] for r in events if r["event"]=="dev"]==list(STEPS),folder)
            require(run["tokens"]==33554432 and run["seed"]==seed,folder)
            model = run["model"]
            require(model["kind"]==("dense" if kind=="narrow" else kind),folder)
            require(model.get("hidden",768)==(256 if kind=="narrow" else 768),folder)
            require(run["params"]==(6163712 if kind in ("dense","independent") else 3804416),folder)
            common = common or run["settings"]
            require(common==run["settings"],"unmatched data, schedule or geometry")
            counts = common[1]
            require(len(counts)==60 and sum(counts)==321863,"wrong dev set")
            losses[i,j] = run["losses"].sum(axis=1)/sum(counts)
    return losses


def render(losses):
    diff = losses[:,0] - losses[:,1]
    overall = np.exp(diff.mean(axis=0))
    loo = np.stack([np.exp(np.delete(diff,i,axis=0).mean(axis=0)) for i in range(len(SEEDS))])
    lines = [
        "# Native Mosaic · чувствительность к инициализации",
        "",
        "На dev по всем шести парам после 4096 шагов отношение PPL A к dense "
        f"равно **{overall[-1]:.5f}** ({100*(overall[-1]-1):+.3f}%). При исключении одной "
        f"пары за раз диапазон составляет **{loo[:,-1].min():.5f}–{loo[:,-1].max():.5f}**. "
        "Это диагностика зависимости от конкретной пары. В основной оценке остаются все шесть seed.",
        "",
        "Каждая PPL рассчитана как экспонента отношения суммы NLL к 321 863 валидным "
        "токенам в 60 документах. Для пар применено геометрическое среднее отношений. "
        "Значения выше 1 соответствуют более высокой PPL у A. Сравнение при равном "
        "числе токенов, 8192 токена на шаг. Все расчёты выполнены до округления.",
        "",
        "## Геометрическое отношение A к dense",
        "",
        "В столбцах «без» исключена одна пара. Границы по пяти парам не являются доверительным интервалом.",
        "",
        "| Шаг | Все 6 | "+" | ".join(f"Без {s}" for s in SEEDS)+" | Мин. | Макс. |",
        "|"+"---:|"*10
    ]
    for j,step in enumerate(STEPS):
        vals = [overall[j],*loo[:,j],loo[:,j].min(),loo[:,j].max()]
        lines.append(f"| {step} | "+" | ".join(f"{v:.5f}" for v in vals)+" |")
    lines.extend(["","## Разрыв PPL по seed, %","",
                  "| Шаг | "+" | ".join(map(str,SEEDS))+" | Все 6 |",
                  "|"+"---:|"*8])
    for j,step in enumerate(STEPS):
        vals = [*np.expm1(diff[:,j]),overall[j]-1]
        lines.append(f"| {step} | "+" | ".join(f"{v*100:+.3f}" for v in vals)+" |")
    for i,seed in enumerate(SEEDS):
        lines.extend(["",f"## Seed {seed}","","| Шаг | A | dense | independent | narrow | tied | A/dense |",
                      "|"+"---:|"*7])
        for j,step in enumerate(STEPS):
            vals = np.exp(losses[i,:,j])
            lines.append(f"| {step} | "+" | ".join(f"{v:.3f}" for v in vals)
                         +f" | {np.exp(diff[i,j]):.5f} |")
    lines.extend(["","## Воспроизведение","","    python native_curves.py raw/runs --out NATIVE_CURVES.md",""])
    return "\n".join(lines)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.write_text(render(collect(args.root)),encoding="utf-8")
