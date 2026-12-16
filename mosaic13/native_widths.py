"""Separate fixed-port bank size changes from fixed-budget granularity changes."""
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


SEEDS=(17,29,43)
SPECS={
    "shared": ("shared",4,8,768),
    "shared12": ("shared",4,12,768),
    "tied": ("tied",4,8,768),
    "tied12": ("tied",4,12,768),
    "dense": ("dense",4,8,768),
    "independent": ("independent",4,8,768),
    "narrow": ("dense",4,8,256),
    "narrow384": ("dense",4,8,384),
    "ports2": ("shared",2,4,768),
    "ports8": ("shared",8,16,768),
    "ports16": ("shared",16,32,768),
}


def validate(root, name, spec, seed):
    kind,p,k,h=spec
    path=root/f"{name}_{seed}"
    metrics=path/"metrics.jsonl"
    r=read(path)
    m=r["model"]
    graph=audit(metrics)
    head=json.loads(metrics.read_text(encoding="utf-8-sig").splitlines()[0])
    cfg=head["config"]
    require(cfg["lr"]==.003 and cfg["batch"]==32 and cfg["steps"]==4096 and
            cfg["eval_every"]==512 and cfg["seed"]==seed,path)
    require((m["kind"],m.get("ports",4),m["blocks"],m["hidden"])==spec,path)
    require(r["tokens"]==33554432 and r["settings"][-1]==(256,4,6,4096),path)
    require(graph["unchanged_endpoints"] and not graph["duplicate_slots"],path)
    if kind in ("shared","random_unique"):
        calls=6*p//k
        require(graph["counts"]==[calls]*k,path)
        if kind=="shared":
            expected=[[(i+i//k)%k for i in range(j*p,(j+1)*p)] for j in range(6)]
            require(head["graph"]["routes"]==expected,path)
    elif kind=="tied":
        calls=6//(k//p)
        require(graph["canonical"]==[[j%(k//p)] for j in range(6)],path)
    else:
        calls=1
        require(graph["counts"]==[1]*(6*p if kind=="independent" else 6),path)
    params=2624768+6*3*256*h//calls
    require(params==r["params"]==head["budget"]["params"],path)
    size=params*4+(48*p if kind in ("shared","independent","random_unique") else 0)
    require(size==head["budget"]["bytes"],path)
    require(head["budget"]["ffn_params"]==params-2624768,path)
    require(head["budget"]["flops_per_token"]==13110272+2*6*3*256*(h-768),path)
    require(len(r["settings"][1])==60 and sum(r["settings"][1])==321863,path)
    r.update(size=size,calls=calls,graph=graph)
    return r


def render(root,balanced=None):
    specs=dict(SPECS)
    if balanced:
        specs[balanced]=("random_unique",16,32,768)
    runs={name:[validate(root,name,spec,seed) for seed in SEEDS] for name,spec in specs.items()}
    def geom(name):
        result=[]
        for r in runs[name]:
            g=r["graph"]
            signatures=len(g["counts"])-sum(len(group)-1 for group in g["identical_columns"])
            result.append((g["distinct"],g["rank"],signatures))
        return result

    def effects(pairs):
        lines=["| Вариант / контроль | Бюджет | 17 | 29 | 43 | Геом. | SD, п.п. |",
               "|---|---|---:|---:|---:|---:|---:|"]
        for a,b in pairs:
            res=compare(list(zip(runs[a],runs[b],strict=True)))
            for field,label in (("equal_tokens","Токены"),("equal_time","Время")):
                e=res[field]
                vals=[*e["seed_deltas_pct"],e["delta_pct"]]
                lines.append(f"| {a} / {b} | {label} | "+" | ".join(f"{x:+.3f}" for x in vals)
                             +f" | {e['seed_sd_pp']:.3f} |")
        return lines

    lines=["# Размер банка и число портов","",
           "Каждая модель обучалась с нуля 4096 шагов по 8192 токена. "
           "Таблицы показывают изменение dev PPL в процентах. Положительный знак "
           "означает худшую PPL у первого варианта. Геометрическое среднее рассчитано "
           "по отношениям PPL, SD обозначает выборочное стандартное отклонение "
           "процентных изменений по трём seed. Равное время определяется отдельно "
           "для каждой пары с интерполяцией NLL на токен между точками dev.",
           "","## Качество и размер","",
           "Число вызовов дано на один адрес за позицию токена. Для tied и dense "
           "единица учёта — целый FFN. В столбце «Наборы» подсчитаны различные "
           "мультимножества адресов по слоям после сортировки портов. "
           "Экономия параметров и байтов рассчитана относительно dense.",
           "","| Вариант | PPL 17 | PPL 29 | PPL 43 | Параметры | Экономия, % | Байты, экономия % | Вызовы | Наборы |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,group in runs.items():
        ppls=[np.exp(r["losses"][-1].sum()/sum(r["settings"][1])) for r in group]
        first=group[0]
        require(len({g[0] for g in geom(name)})==1,"varying distinct row count")
        lines.append(f"| {name} | "+" | ".join(f"{p:.3f}" for p in ppls)
                     +f" | {first['params']} | {100*(1-first['params']/6163712):.4f} "
                     +f"| {100*(1-first['size']/24654848):.4f} | {first['calls']} "
                     +f"| {geom(name)[0][0]} |")
    lines.extend(["","## Четыре порта, меняется число уникальных блоков","",
                  "Ширина блока 192. У shared12, tied12 и narrow384 одинаковое число "
                  "параметров. В narrow384 уменьшается ширина FFN, размер представления "
                  "декодера остаётся 256. Первая схема использует 12 адресов, вторая "
                  "циклически повторяет три целых FFN.",
                  "","Карта shared12 в порядке слоёв, адреса с нуля отсортированы внутри слоя.","",
                  "    "+str(runs["shared12"][0]["graph"]["canonical"]),
                  "",*effects([("shared12",c) for c in ("tied12","narrow384","dense","independent","shared")]+
                               [("shared",c) for c in ("tied","narrow","dense","independent")]),
                  "","## Одинаковый бюджет, меняются число портов и ширина блока","",
                  "K = 2p, где p — число портов. Каждый блок вызывается в трёх слоях. "
                  "Меняется доля блоков, одни и те же группы которых всегда вызываются вместе.",
                  "",*effects([(c,"shared") for c in ("ports2","ports8","ports16")]+
                               ([(balanced,"ports16")] if balanced else [])),
                  "","## Структура фактических карт","",
                  "Одинаковые столбцы матрицы вызовов соответствуют совместно используемым "
                  "адресам. Число различных столбцов и ранги приведены в порядке 17, 29, 43.",
                  "","| Вариант | Ширина | Разных столбцов | Ранг |","|---|---:|---|---|"])
    for name,(kind,p,k,h) in specs.items():
        if kind in ("shared","random_unique"):
            g=geom(name)
            lines.append(f"| {name} | {h//p} | "+", ".join(str(row[2]) for row in g)
                         +" | "+", ".join(str(row[1]) for row in g)+" |")
    if balanced:
        groups=[max(map(len,r["graph"]["identical_columns"]),default=1)
                for r in runs[balanced]]
        lines.extend(["",f"В {balanced} при тех же 32 блоках и 16 портах меняется только "
                      "статическая карта. Каждый блок по-прежнему используется в трёх слоях, "
                      "повторов внутри слоя нет. Максимальная группа адресов, которые "
                      "всегда применяются вместе, уменьшается с 14 до "
                      +", ".join(map(str,groups))+" соответственно. Из шести слоёв можно "
                      "выбрать 20 троек. Увеличение разнообразия троек само по себе "
                      "не гарантирует уменьшения потерь. Эффект зависит и от назначения "
                      "конкретных адресов на слои."])
    lines.extend(["","## Воспроизведение","",
                  "    python native_widths.py raw/runs --out NATIVE_WIDTHS.md"+
                  (f" --balanced {balanced}" if balanced else ""),""])
    return "\n".join(lines)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--balanced",help="balanced P16 directory prefix without _seed")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(render(args.root,args.balanced),encoding="utf-8")
