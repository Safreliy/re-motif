"""Build the self-contained Russian report from audited ledgers and NM4 files."""
import argparse
from collections import defaultdict
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import re
import data
import report_atlas as atlas
import report_growth as growth
import report_findings as findings
import report_extra as extra
import report_blocks as probes
import report_profile as profile
import report_pairs

HERE=Path(__file__).resolve().parent
DOCS=HERE.parents[1]/"docs/mosaic4"
KEY=("method","task","k","seed","support")
LABELS={
    "free_grow":["Рост","Поиск карты с составными типами, обученная на поддержке гребневая регрессия."],
    "free_static":["База","Тот же поиск с библиотекой из 64 примитивов. Их веса учатся на исходных задачах."],
    "dag_grow":["DAG + рост","Произвольные источники и выходы в пределах бюджетов. Библиотека с двумя поколениями."],
    "dag_static":["DAG + база","Тот же свободный генератор с базовыми типами."],
    "fixed_grow":["Фикс. + рост","Задана внешняя схема, выбираются адреса типов, включая составные."],
    "fixed_static":["Фикс. + база","Задана внешняя схема, выбираются адреса примитивов."],
    "random":["Случайная","Повторный поиск из 32 карт. Направления строк случайные, нормы и смещения сохранены. Внутри составных типов переставлены порты и заменены дочерние типы того же поколения, размера и числа портов. Полная развёртка и победившие карты могут различаться по цене."],
    "damage":["Повреждение","Замена библиотеки после выбора карты и обучения головы."],
    "untrained":["Без обучения","Адаптация с исходной библиотекой примитивов без обучения на source."],
    "discrete_grow":["Дискретная + рост","Составные типы, фиксированное чтение. На поддержке выбираются карта и выходы."],
    "discrete_static":["Дискретная + база","Только примитивы, фиксированное чтение, дискретная адаптация."],
    "iii":["Абляция IV","Для вторых входов пар 2→2 доступны смещения ±1 и ±3. Это ограниченная схема IV с ReLU. Исходное ядро III с tanh проверено отдельно."],
    "free_weights":["Свободные веса","Отдельные параметры в местах вызовов обучаются на поддержке."],
    "head_only":["Только голова","Та же ширина, 192 признака из средних 4×4 по каждому каналу."],
    "linear_q4":["Линейная Q4","Гребневая регрессия на всех 3 072 значениях, 4-битные коэффициенты."],
    "cnn":["CNN","Три блока свёртка, BatchNorm, ReLU и MaxPool. Обучение на поддержке."],
    "cnn_aug":["CNN + аугм.","CNN с отражением и случайным кадрированием."],
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_raw(files,stats):
    raw={}
    hashes=[]
    for f in files:
        for row in lines(f):
            key=tuple(row[k] for k in KEY)
            if key in raw:
                raise ValueError(f"Duplicate raw key {key}")
            raw[key]=row
            hashes.append((key,sha256(bytes(row["pred"])).hexdigest()))
    if sha256(json.dumps(sorted(hashes)).encode()).hexdigest()!=stats["predictions_sha"]:
        raise ValueError("Raw prediction ledger differs from statistics")
    if len(raw)!=stats["records"] or sum(x["n"] for x in raw.values())!=stats["predictions"]:
        raise ValueError("Ledger counts differ")
    return raw


def replay_details(path,raw,spec):
    total=dict(disagree=0,n=0,records=0)
    grouped={}
    for r in lines(path/"replay.jsonl"):
        key=tuple(r[k] for k in KEY)
        ref=raw[key]
        if r["reference_correct"]!=ref["correct"] or r["n"]!=ref["n"]:
            raise ValueError(f"Different reference {key}")
        if not r["disagree"] and r["predictions_sha256"]!=sha256(bytes(ref["pred"])).hexdigest():
            raise ValueError("Prediction digest mismatch")
        total["disagree"]+=r["disagree"]
        total["n"]+=r["n"]
        total["records"]+=1
        if "gray" not in r:
            continue
        domain=spec[r["task"]]["dataset"]
        item=grouped.setdefault((domain,r["method"]),dict(dataset=domain,method=r["method"],
                   n=0,correct=0,bgr=dict(changed=0,correct=0),gray=dict(changed=0,correct=0)))
        for k in ("n","correct"):
            item[k]+=r[k]
        for mode in ("bgr","gray"):
            for k in ("correct","changed"):
                item[mode][k]+=r[mode][k]
    return total,list(grouped.values())


def build_payload(args):
    stats=read(args.stats)
    raw=read_raw(args.ledger,stats)
    manifest=args.docs/"manifest.json"
    if sha256(manifest.read_bytes()).hexdigest()!=stats["manifest"]:
        raise ValueError("Manifest differs from audit")
    spec=read(manifest)["tasks"]
    test=stats["split"]=="test"
    groups=read(args.docs/"test.json") if test else {k:s["hold"] for k,s in spec.items()}
    sets={spec[t]["dataset"] for m,t,k,s,r in raw if m=="free_grow" and (k,s,r)==(100,0,0)}
    images={ds:data.read(getattr(args,ds),ds)[0]["test" if test else "train"] for ds in sets}
    names={ds:atlas.labels(getattr(args,ds),ds) for ds in sets}
    gallery=atlas.payload(args.models,raw,spec,groups,images,names)
    if any(key[0]=="dag_grow" for key in raw):
        secondary=atlas.payload(args.models,raw,spec,groups,images,names,method="dag_grow")
        gallery["libraries"].update(secondary["libraries"])
        for key,entry in secondary["maps"].items():
            gallery["maps"]["dag-"+key]=entry
    if not gallery["maps"]:
        raise ValueError("No compact K=100 models")
    primary=next(x for x in stats["pairs"] if (x["dataset"],x["k"],x["a"],x["b"])==
                 ("c100",100,"free_grow","free_static"))
    audit,colors=replay_details(args.models,raw,spec)
    archive=read(args.models/"unpack-all.json")
    for file,field in (("manifest.csv","manifest_sha256"),("models.zip","archive_sha256")):
        assert sha256((args.models/file).read_bytes()).hexdigest()==archive[field]
    assert archive["total"]["runs"]==read(args.models/"summary.json")["total"]["archived"]
    rate=read(args.rate) if args.rate else None
    if rate and rate["split"]!=stats["split"]:
        raise ValueError("Rate experiment from wrong split")
    pairs=report_pairs.grid(raw,spec,groups,read((args.audits or args.docs)/"audit_sensitivity.json"))
    return dict(stats=stats,pairGrid=pairs,archive=archive,primary=primary,atlas=gallery,labels=LABELS,rate=rate,
                proposals=growth.proposals(args.source),sites=read(DOCS/"report-sites.json"),lineage=read(args.graphs/"graph_lineage.json"),device=read(args.device or args.source/"ledger.json"),
                tasks={k:dict(name=atlas.task_name(k),dataset=v["dataset"]) for k,v in spec.items()},
                duplicates=read(DOCS/"report-overlap.json"),colors=colors,replay=audit)


def render(d,sections):
    def text(file):
        return (HERE/file).read_text(encoding="utf-8")
    scripts="\n".join(text("report_"+part+".js") for part in ["compute","graph","atlas","tables","lineage","device"])
    payload=json.dumps(d,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    tokens=dict(style=text("report.css"),atlas=text("report_atlas.html"),scripts=scripts,
                payload=payload,**sections)
    html=re.sub(r"@@([a-z]+)@@",lambda m:tokens[m.group(1)],text("report_template.html"))
    if "@@" in html:
        raise ValueError("Unresolved template")
    return html


def sections(d,args):
    pair=d["primary"]
    audits=args.audits or args.docs
    profiles=args.profiles or args.source
    if d["stats"]["split"]!="test":
        headline="Проверка на обучающей части"
    elif not pair.get("planned_grid") or not pair.get("exact_replay"):
        headline="Доказательств для полного вывода недостаточно"
    elif pair.get("accuracy_threshold"):
        headline="Рост прошёл критерий точности"
    elif pair.get("cost_threshold"):
        headline="Рост прошёл критерий экономии"
    else:
        headline="Преимущество роста по заданным критериям не подтверждено"
    return dict(phase="официальный тест" if d["stats"]["split"]=="test" else "валидация",
        headline=headline,conclusions=findings.conclusions(d["stats"]),
        invariance=extra.invariance(read(profiles/"invariance.json")),
        blocks=probes.blocks(read(audits/"audit_blocks.json"))+
               probes.selection(read(audits/"audit_block_cv.json"))+probes.limits(read(audits/"audit_block_budget.json"))+
               probes.weights(read(audits/"audit_block_weights.json"))+
               probes.deep(read(audits/"audit_deep.json"),read(args.graphs/"graph_deep_summary.json"),
                           read(args.graphs/"graph_deep_replay.json"),read(args.source/"zd0/prefix.json"))+
               probes.deadline(read(audits/"audit_deadline.json"))+
               probes.readout(read(audits/"audit_readout.json"))+
               probes.duration(read(audits/"audit_duration.json"))+
               probes.shifted(read(audits/"audit_shift.json")),
        secondary=extra.sensitivity(read(audits/"audit_sensitivity.json"))+
                 extra.historical(read(audits/"audit_iii_native.json"),read(audits/"audit_iii.json")),
        matched=(findings.field_section(read(args.models/"fields.json"),LABELS) if (args.models/"fields.json").exists() else "")+
                (findings.center_section(d["rate"],read(DOCS/"report-rate-center/summary.json")) if d["rate"] else "")+extra.mac(read(audits/"audit_mac.json")),
        growth=growth.growth(args.source,read(args.graphs/"graph_damage.json"))+
               extra.use(read(args.graphs/"graph_lineage_summary.json"))+findings.pool_section(read(DOCS/"report-pool/summary.json"))+
               extra.folds(read(audits/"audit_folds.json"))+extra.factor(read(audits/"audit_factor.json")),
        device=(HERE/"report_device.html").read_text(encoding="utf-8")+extra.timing(read(args.source/"timing.json"))+
               extra.cache(read(profiles/"compiler.json"))+profile.section(args.source),
        protocol=growth.validation(read(args.docs/"validation_rank.json")),replay=findings.clean_repeat(read(audits/"audit_clean.json"))+findings.audit_text(d)+
               (findings.differences_section(read(args.models/"differences.json")) if (args.models/"differences.json").exists() else ""))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs",type=Path,default=DOCS)
    parser.add_argument("--models",type=Path,required=True)
    parser.add_argument("--stats",type=Path,required=True)
    parser.add_argument("--ledger",type=Path,nargs="+",required=True)
    parser.add_argument("--profiles",type=Path)
    parser.add_argument("--audits",type=Path)
    parser.add_argument("--graphs",type=Path,default=DOCS)
    parser.add_argument("--source",type=Path,default=DOCS/"raw")
    parser.add_argument("--rate",type=Path)
    parser.add_argument("--device",type=Path)
    parser.add_argument("--c100",type=Path,default=Path("/tmp/mosaic3_data_7f7a2ea/cifar-100-binary.tar.gz"))
    parser.add_argument("--c10",type=Path,default=Path("/tmp/mosaic4_rgb/cifar-10-binary.tar.gz"))
    parser.add_argument("--out",type=Path,default=Path("REPORT-MOSAIC-4.html"))
    args=parser.parse_args()
    payload=build_payload(args)
    args.out.write_text(render(payload,sections(payload,args)),encoding="utf-8",newline="\n")
