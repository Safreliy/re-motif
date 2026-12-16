"""Dev-only comparison on the common seeds of the main, long and large series."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .pair_native import read, compare, require
    from .route_audit import audit
else:
    from pair_native import read, compare, require
    from route_audit import audit


SEEDS = (17,29,43)
CONTROLS = ("dense","independent","tied","narrow")
SERIES = (("",256,6,8,4096), ("large_",384,8,16,4096), ("long_",256,6,8,8192))


def collect(root):
    result = []
    data = None
    for prefix,d,layers,k,steps in SERIES:
        width = d*3
        rows = [[(i+i//k)%k for i in range(4*j,4*j+4)] for j in range(layers)]
        common = d*4096 + 4*layers*d*d + (2*layers+1)*d
        full = common + 3*d*width*layers
        shared = common + 3*d*(width//4)*k
        runs = {}
        for name in ("shared",*CONTROLS):
            runs[name]=[]
            for seed in SEEDS:
                path=root/f"{prefix}{name}_{seed}"
                r=read(path)
                metrics=path/"metrics.jsonl"
                start=json.loads(metrics.read_text(encoding="utf-8-sig").splitlines()[0])
                cfg=start["config"]
                graph=audit(metrics)
                data=data or r["settings"][:3]
                require(data==r["settings"][:3] and len(data[1])==60 and
                        sum(data[1])==321863 and data[2]==256,path)
                require(cfg["seed"]==seed and cfg["steps"]==steps and cfg["lr"]==.003
                        and cfg["batch"]==32 and cfg["eval_every"]==steps//8,path)
                require(r["settings"][-1]==(d,d//64,layers,4096),path)
                model=r["model"]
                hidden=width*k//(4*layers) if name=="narrow" else width
                require(model["kind"]==("dense" if name=="narrow" else name)
                        and model["hidden"]==hidden and model.get("ports",4)==4,path)
                params=full if name in ("dense","independent") else shared
                budget=start["budget"]
                require(r["params"]==params==budget["params"] and
                        budget["ffn_params"]==params-common,path)
                size=params*4+(layers*4*8 if name in ("shared","independent") else 0)
                require(size==budget["bytes"],path)
                require(graph["unchanged_endpoints"],path)
                if name=="shared":
                    require(model["blocks"]==k and start["graph"]["routes"]==rows,path)
                    require(graph["counts"]==[layers*4//k]*k and not graph["duplicate_slots"],path)
                    assembly=graph
                elif name=="independent":
                    require(graph["counts"]==[1]*(4*layers),path)
                else:
                    n=k//4 if name=="tied" else layers
                    require(graph["canonical"]==[[j%n] for j in range(layers)],path)
                runs[name].append(r)
        pairs={name:compare(list(zip(runs["shared"],runs[name]))) for name in CONTROLS}
        ppl={name:[float(np.exp(r["losses"][-1].sum()/sum(data[1]))) for r in group]
             for name,group in runs.items()}
        result.append(dict(d=d,steps=steps,layers=layers,k=k,rows=rows,graph=assembly,full=full,
                           shared=shared,pairs=pairs,ppl=ppl))
    return result


def render(series):
    text=["# Масштаб и длительность обучения A", "",
          "Общие seed 17, 29 и 43. В каждой серии 15 запусков и 120 оценок dev. "
          "Положительное изменение означает более высокую PPL у A. Для сравнения по времени "
          "используется меньший train_s в каждой паре с линейной интерполяцией NLL на токен. "
          "Время выравнивается внутри размера модели. В последнем столбце приведено "
          "геометрическое среднее отношений в пересчёте на проценты.",
          "", "## A относительно контролей, %", "",
          "| Контроль | Условие | d | Шаги | 17 | 29 | 43 | Среднее |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in CONTROLS:
        for field,label in [("equal_tokens","Токены"),("equal_time","Время")]:
            for s in series:
                values=s["pairs"][name][field]
                row=[*values["seed_deltas_pct"],values["delta_pct"]]
                text.append(f"| {name} | {label} | {s['d']} | {s['steps']} | "+
                            " | ".join(f"{v:+.3f}" for v in row)+" |")
    text.extend(["","## Абсолютные dev PPL и бюджет","",
                 "У A, tied и narrow одинаковое число параметров. У dense и independent "
                 "одинаковый полный бюджет. Токены на параметр считаются по всем обучающим "
                 "позициям, включая повторные показы. Экономия приведена для A относительно dense.",
                 ""])
    for s in series:
        tokens=s["steps"]*8192
        small,full=s["shared"],s["full"]
        text.extend([f"### d={s['d']}, слоёв {s['layers']}, шагов {s['steps']}","",
                     f"Позиций {tokens:,}. Параметров у A {small:,}, у dense {full:,}. "
                     f"Экономия {100*(1-small/full):.3f}% параметров, "
                     f"{100*(1-(4*small+s['layers']*32)/(4*full)):.3f}% байтов с картой. "
                     f"Позиций на параметр соответственно {tokens/small:.3f} и {tokens/full:.3f}.",
                     "", "| Модель | 17 | 29 | 43 |","|---|---:|---:|---:|"])
        for name,ppl in s["ppl"].items():
            text.append(f"| {name} | "+" | ".join(f"{v:.3f}" for v in ppl)+" |")
        g=s["graph"]
        text.extend(["",f"У A {s['k']} блоков по {g['counts'][0]} вызова на позицию, "
                     f"{g['distinct']} различных наборов, ранг {g['rank']}. "
                     "Фактические карты совпадают между seed и в начале и конце обучения.",
                     "",f"    {s['rows']}",""])
    text.extend(["## Ограничения","",
                 "При переходе d256 → d384 меняются ширина, глубина, банк и частота повторного "
                 "вызова. При одинаковых 33 554 432 позициях на параметр приходится меньше "
                 "обучающих примеров. Изолировать эффект ширины из этого сравнения нельзя. "
                 "Для длинной серии меняется также расписание скорости обучения. "
                 "Сравнения здесь не используют закрытый тест.","",
                 "    python native_scale.py raw/runs --out NATIVE_SCALE.md",""])
    return "\n".join(text)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(render(collect(args.root)),encoding="utf-8")
