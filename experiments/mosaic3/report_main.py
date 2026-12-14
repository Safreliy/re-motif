"""Load frozen official queues and build all tables from task-level observations."""
from pathlib import Path
from collections import defaultdict
from statistics import mean
import json
from export_replay import logs, read, maps, classes
from export_routes import analyze
from report_atlas import atlas_record
from report_base import KEYS, LABEL, number, signed, table
from report_results import primary,diagnostic_section,by_class,paired,ci
from report_protocol import protocol_section,exploration_section
from report_evidence import control_section,damage_section,routes_section,split_section,CONTROLS
from report_compute import timing_section
from report_price import support_section,price_section
from stats import compare


def adaptation(root, name, **filters):
    rows=[r for r in logs(root/name) if not r["config"].get("pretrain") and
          all(r[key]==value for key,value in filters.items())]
    if any(r["phase"]!="test" or not r["freeze"] for r in rows):
        raise ValueError("Expected a frozen test queue "+name)
    return rows


def atlas_data(root,dataset):
    cells=[]
    reference={}
    for folder,shot in [("main",20),("domains",50),("direct",None),("controls",20)]:
        for row,m in maps(root/folder,"discrete_*.json" if folder=="controls" else "*.json"):
            if row["seed"]!=200 or row["rep"]!=0:continue
            origin=row["config"].get("pretrain",False)
            if origin and folder!="main":continue
            if folder=="direct":
                if row["method"]!="hl" or row["task"] not in (16,-1):continue
            elif not origin and row["shot"]!=shot:continue
            if not origin and not (row["phase"]=="test" and row["freeze"]):
                raise ValueError("Unfrozen atlas row")
            order=(3 if folder=="direct" else 2 if folder=="controls" else int(origin),
                   folder!="main",row["task"],row["method"],row["id"])
            item=atlas_record(dataset,row,m,official=True)
            key=row["task"],row["method"]
            if folder=="main" and not origin:
                reference[key]=row,item
            if folder=="controls":
                a,peer=reference[key]
                if (m["train_head"] or peer["library"]!=item["library"] or
                        any(row[k]["ids_hash"]!=a[k]["ids_hash"] for k in ("support","query"))):
                    raise ValueError("Unmatched discrete control")
                item["title"]="Фиксированное чтение · "+item["title"]
                for src,dst in ((item,peer),(peer,item)):
                    src["paired_readout"]=dst["id"]
            cells.append((order,item))
    atlas=[a for _,a in sorted(cells,key=lambda x:x[0])]
    same=[a for a in atlas if a["method"]=="hl" and (a["C"]==5 or a["direct"])]
    if len({a["library"] for a in same})!=1:
        raise ValueError("Source/target mismatch")
    return atlas


def scale_section(root,primary_rows):
    groups=defaultdict(list)
    for name in ("wide","capacity","secondary"):
        for r in adaptation(root,name):
            groups[name,r["config"]["family"]].append(r)
    if not groups:return ""
    reference={(r["method"],r["task"],r["seed"],r["rep"]):r for r in primary_rows}
    def delta(r):
        a=reference[r["method"],r["task"],r["seed"],r["rep"]]
        if any(r[k]["ids_hash"]!=a[k]["ids_hash"] for k in ("support","query")):
            raise ValueError("Unpaired shape control")
        return 100*(r["acc"]-a["acc"])
    rows=[]
    changes=[]
    cost_rows=[]
    from bits import count
    from report_results import cell_config
    counts={k:len({(f,r["method"]) for (name,f),g in groups.items() if name==k for r in g})
            for k in ("wide","capacity","secondary")}
    def order(item):
        (name,family),g=item
        c=g[0]["config"]
        return name,c["W"],c["L"],c["M"],family
    for (name,family),g in sorted(groups.items(),key=order):
        cfg=g[0]["config"]
        series=dict(wide="Размер",capacity="Словарь",secondary="v21")[name]
        line=[series,cfg["W"],cfg["L"],cfg["K"],cfg["M"]]
        baseline=["База",64,8,16,8]
        for k in KEYS:
            items=[r for r in g if r["method"]==k]
            if not items:
                line.append("—")
                baseline.append("—")
                continue
            v=paired(items,delta,counts[name])
            score=100*mean(r["acc"] for r in items)
            line.append(number(score))
            baseline.append(number(score-v["mean"]))
            changes.append([family,LABEL[k],len(items),signed(v["mean"]),ci(v),ci(v,True)])
        if name=="wide":
            cfgs={r["method"]:cell_config(r) for r in g}
            costs=[count(cfgs[k],16)["total"] for k in ("ff","hl")]
            contrast=compare(g)["contrasts"]["hl-ff"]
            cost_rows.append([f'{cfg["W"]}×{cfg["L"]}',*[number(x,0) for x in costs],
                              number(100*(1-costs[1]/costs[0]))+" %",signed(contrast["mean"]),
                              ci(contrast),ci(contrast,True)])
        if baseline not in rows:rows.append(baseline)
        rows.append(line)
    tbl=table(["Серия","W","L","K","M","1","2","3","4"],rows)
    wide=""
    if cost_rows:
        costs=table(["W×L","FF, бит","HL, бит","Экономия","4 − 1","95% ДИ","ДИ × 4"],cost_rows)
        wide=f"""<h3>Широкие карты при N=16</h3><div class="paper">{costs}</div>
        <p>При каждой форме обучали новые библиотеки, пять банков и три поддержки. Цена при 16 картах включает библиотеку, голову FP32 каждой задачи и все адреса. Разность 4 − 1 в п.п. сравнивает две модели одинаковой формы. Поправка в последнем столбце относится к четырём контрастам внутри формы.</p>"""
    diff=table(["Серия","Вариант","Пар","Δ, п.п.","95% ДИ","С поправкой"],changes)
    return f'''<details><summary>Ширина, глубина, размер словаря и дополнительный поиск</summary>
    <div class="paper">{tbl}</div>
    <p>Точность, %. База — основная v08 на тех же seed и выборках, что у следующих за ней строк. Здесь банк обучали заново для каждой конфигурации. В серии словарей меняли число определений только у иерархических вариантов. При изменении W меняется и разрешение входа. Серия v21 выбрана отдельно из дополнительных вариантов на validation.</p>
    {wide}
    <div class="paper">{diff}</div>
    <p>Из точности каждой формы вычитаем точность базовой формы того же варианта. Показаны парные интервалы и дополнительная поправка Бонферрони внутри каждой серии.</p></details>'''


def additional_controls(root,source):
    rows=adaptation(root,"more_controls")+adaptation(root,"domain_controls")
    if not rows:return ""
    refs={(r["dataset"],r["shot"],r["task"],r["seed"],r["rep"]):r for r in source if r["method"]=="hl"}
    variants=[]
    for shot in (5,100):
        for mode,label in (("discrete","Фиксированная голова"),("shared","Общий банк №4")):
            chosen=[r for r in rows if r["config"]["family"]==mode and r["shot"]==shot]
            if not chosen:continue
            for r in chosen:
                a=refs["cifar",shot,r["task"],r["seed"],r["rep"]]
                if any(a[k]["ids_hash"]!=r[k]["ids_hash"] for k in ("support","query")):
                    raise ValueError("Unpaired discrete or shared controls")
            x=compare(chosen)
            effect=x["contrasts"]["hl-ff"]
            variants.append([shot,label,*[number(x["accuracy"][k]["mean"]) for k in KEYS],
                             signed(effect["mean"]),ci(effect),ci(effect,True)])
    by_method=defaultdict(list)
    for r in rows:
        if r["method"] in CONTROLS:by_method[r["dataset"],r["shot"],r["method"]].append(r)
    configs=sorted({(dataset,shot) for dataset,shot,_ in by_method})
    panels=[]
    if variants:
        extra=table(["На класс","Режим","1","2","3","4","4 − 1","95% ДИ","ДИ × 4"],variants)
        panels.append(f"""<h3>CIFAR-100 · фиксированная голова или общая библиотека</h3>
        <div class="paper">{extra}</div>
        <p>Десять банков и три поддержки. В первом режиме на целевой задаче меняются только дискретные решения, у каждого метода свой банк. Во втором все получают библиотеку №4 и обучают свою голову. В каждой строке поправка охватывает четыре контраста этой сетки.</p>""")
    for ds,shot in configs:
        title={"mnist":"Fashion → MNIST","fashion":"MNIST → Fashion","cifar":"CIFAR-100"}[ds]
        methods=[k for k in CONTROLS if (ds,shot,k) in by_method]
        def delta(r):
            ref=refs[ds,shot,r["task"],r["seed"],r["rep"]]
            for k in ("support","query"):
                if ref[k]["ids_hash"]!=r[k]["ids_hash"]:raise ValueError("Unpaired extra controls")
            return (ref["acc"]-r["acc"])*100
        body=[]
        for k in methods:
            values=by_method[ds,shot,k]
            v=paired(values,delta,len(methods))
            score=100*mean(r["acc"] for r in values)
            body.append([CONTROLS[k],len(v["margins"]["seed"]),number(score),number(score+v["mean"]),
                         signed(v["mean"]),ci(v),ci(v,True)])
        tbl=table(["Метод","Seed","Тест, %","№4, %","4 − метод","95% ДИ",f"ДИ × {len(methods)}"],body)
        panels.append(f'<h3>{title} · {shot} на класс</h3><div class="paper">{tbl}</div>')
    return f'''<details><summary>Контроли при другой поддержке и в других доменах</summary>
    <p>В каждой строке вариант 4 пересчитан на той же части запусков, что и контроль. Для междоменных сравнений это пять стартов из десяти. Пары совпадают по запросам, поддержке и seed. В таблицах отдельных контролей поправка Бонферрони учитывает число контролей при одном размере поддержки в одном домене. Разности в п.п.</p>
    {"".join(panels)}</details>'''


def replay_section(atlas):
    checks=[m["audit"] for m in atlas]
    refs=sum(c["n"] for c in checks)
    hashes=sum(c["match_hash"] for c in checks)
    matrices=sum(c["match_cm"] for c in checks)
    maxerr=max([c["example_error"] for c in checks if c["example_count"]] or [0])
    return f'''<section id="replay"><div class="eyebrow">Воспроизводимость</div>
    <h2>От пикселей до ответа</h2>
    <p>На {len(atlas)} картах из интерактивной части заново прочитано {number(refs,0)} запросов с учётом повторного применения карт. После упаковки в NM3 и разреженного декодирования NumPy совпало {hashes} из {len(atlas)} хешей предсказаний и {matrices} матриц ошибок. Максимальное абсолютное расхождение сохранённых логитов {maxerr:.3g}.</p>
    <p>Для просмотра выбраны банк 200 и первая поддержка. Проверка в браузере независимо исполняет выбранный граф на представленных примерах. Зелёные и красные рёбра показывают сами веса, а вклад учитывает также значение входа.</p>
    <details><summary>Файлы и команды</summary>
    <p>Исходный код в experiments/mosaic3, журналы и манифесты в docs/mosaic3. Формат двоичного потока описан в export.md. Для повторения нужны исходные данные и зафиксированные журналы. DATA обозначает корень кеша.</p>
    <pre>python -m unittest discover -s experiments/mosaic3 -p 'test_export*.py'
python experiments/mosaic3/export_replay.py DATA docs/mosaic3/operator/main replay --official
node experiments/mosaic3/verify_browser.mjs REPORT-MOSAIC-3.html</pre></details></section>'''


def assemble(args,build):
    root=args.operator
    from report_additional import depth_section,bank_panel,disjoint_panel,precision_panel
    docs=root.parent
    main=list(logs(root/"main"))
    allshots=[r for r in main if not r["config"].get("pretrain")]
    primary_rows=[r for r in allshots if r["shot"]==20]
    if not primary_rows or any(r["phase"]!="test" or not r["freeze"] for r in allshots):
        raise ValueError("Frozen primary data required")
    if set(r["task"] for r in primary_rows)!={16,17,18,19}:
        raise ValueError("Wrong target tasks")
    ids={i:classes(args.data,"cifar",i) for i in range(16,20)}
    before=primary(primary_rows,ids)
    from report_overlap import overlap_section
    before+=overlap_section(args.data,primary_rows)
    atlas=atlas_data(root,args.data)
    sections=[diagnostic_section(primary_rows)]
    if (docs/"path-energy"/"summary.json").is_file():
        from report_additional import energy_panel
        sections.append(energy_panel(docs/"path-energy"/"summary.json"))
    standard=analyze((r,m) for r,m in maps(root/"main") if r["shot"]==20)
    common=None
    if (root/"common_init").exists():
        common=analyze(maps(root/"common_init"),("fl","hl"),True)
    sections.append(routes_section(standard,common))
    if (docs/"export-consistency.json").is_file():
        from report_additional import consistency_panel
        sections.append(consistency_panel(docs/"export-consistency.json"))
    if (docs/"cross-init"/"summary.json").is_file():
        from report_additional import cross_init_panel
        sections.append(cross_init_panel(docs/"cross-init"))
    if (docs/"bank-changes.json").is_file():
        sections.append(bank_panel(docs/"bank-changes.json"))
    if (docs/"export-disjoint"/"summary.json").is_file():
        sections.append(disjoint_panel(docs/"export-disjoint"/"summary.json"))
    if (docs/"export-identity.json").is_file():
        from report_additional import identity_panel
        sections.append(identity_panel(docs/"export-identity.json"))
    if (docs/"export-rewire"/"summary.json").is_file():
        from report_additional import rewire_panel
        sections.append(rewire_panel(docs/"export-rewire"/"summary.json",common))
    if (docs/"switches"/"summary.json").is_file():
        from report_additional import switch_panel
        sections.append(switch_panel(docs/"switches"/"summary.json"))
    if (docs/"skip"/"summary.json").is_file():
        from report_additional import skip_panel
        sections.append(skip_panel(docs/"skip"/"summary.json"))
    if (docs/"locality"/"summary.json").is_file():
        from report_additional import locality_panel
        sections.append(locality_panel(docs/"locality"/"summary.json"))
    if (docs/"local-ste"/"summary.json").is_file():
        from report_additional import gradient_panel
        sections.append(gradient_panel(docs/"local-ste"/"summary.json"))
    if args.contributions:
        from report_evidence import contribution_section
        sections.append(contribution_section(read(args.contributions)))
    if (docs/"export-stability"/"summary.json").is_file():
        from report_additional import stability_panel
        sections.append(stability_panel(docs/"export-stability"/"summary.json"))
    domains=adaptation(root,"domains")
    controls=adaptation(root,"controls")
    if controls:
        sections.append(control_section(primary_rows,controls))
        from report_evidence import control_overview
        before+=control_overview(primary_rows,controls)
    sections.append(support_section(allshots,domains))
    for ds in ["mnist","fashion"]:
        g=[r for r in domains if r["dataset"]==ds and r["shot"]==50]
        if g:
            sections.append(f'<details><summary>{ds.upper()} · все классы при 50 метках</summary>'+
                            by_class(g,{-1:range(10)})+'</details>')
    sections.append(additional_controls(root,allshots+domains))
    damage=read(args.damage) if args.damage else None
    replay=docs/"export-head"/"summary.json"
    head_stats=None
    if replay.is_file():
        head_stats=read(replay)
        records=read(replay.parent/"records.json")
        if len(records)!=400 or sum(x["n"] for x in records)!=head_stats["n"]:
            raise ValueError("Wrong paired head records")
        head_stats["q4_changed"]=sum(x["4"]["changed"] for x in records)
        from report_atlas import attach_heads
        attach_heads(atlas,replay.parent)
    sections.append(price_section(primary_rows,adaptation(root,"equal1"),adaptation(root,"equal16"),
                                  damage,controls,head_stats))
    from report_price import check_equal
    sections.append(check_equal(root,args.data))
    if (docs/"entropy"/"summary.json").is_file():
        from report_additional import entropy_panel
        sections.append(entropy_panel(docs/"entropy"/"summary.json"))
    if (docs/"rate-val"/"summary.json").is_file():
        from report_additional import rate_panel
        sections.append(rate_panel(docs/"rate-val"/"summary.json"))
    if (docs/"rate-target"/"summary.json").is_file():
        from report_additional import target_panel
        sections.append(target_panel(docs/"rate-target"/"summary.json"))
    if damage:sections.append(damage_section(damage,primary_rows))
    splits=adaptation(root,"splits")
    secondary=adaptation(root,"secondary")
    if splits:sections.append(split_section(splits,secondary,root))
    elif secondary:
        from report_evidence import secondary_price
        sections.append(secondary_price(root,secondary))
    sections.append(scale_section(root,primary_rows))
    if (docs/"cross-shape"/"devices.json").is_file():
        from report_additional import shape_panel
        sections.append(shape_panel(docs/"cross-shape"))
    if (root/"direct"/"logs.jsonl.gz").exists():
        from report_transfer import direct_section
        direct=adaptation(root,"direct")
        sections.append(direct_section(root,direct,adaptation(root,"wide"),domains))
        if (docs/"export-stability"/"direct.json").is_file():
            from report_transfer import direct_profiles
            sections.append(direct_profiles(docs/"export-stability",direct))
    from report_validation import validation_panels
    sections.append(validation_panels(root))
    if (docs/"depth-confirm"/"types.json").is_file():
        sections.append(depth_section(docs/"depth-confirm"))
    if all((docs/name/"summary.json").is_file() for name in ("depth-extra","depth-folds")):
        from report_additional import depth_followup
        sections.append(depth_followup(docs/"depth-extra"/"summary.json",docs/"depth-folds"/"summary.json"))
    from report_additional import inner_panel
    for name in ("episodes","address-head"):
        path=docs/name/"summary.json"
        if path.is_file():
            sections.append(inner_panel(path,name=="address-head"))
    if (docs/"episode-val"/"summary.json").is_file():
        from report_additional import episode_validation
        sections.append(episode_validation(docs/"episode-val"/"summary.json"))
    if args.extensions:sections.append(exploration_section(read(args.extensions)))
    sections.append(protocol_section(root))
    summaries={f.parent.name:read(f) for f in sorted(root.glob("*/summary.json"))
               if "task_steps" in read(f)}
    for key,summary in summaries.items():
        coverage=root/key/"coverage.json"
        if coverage.is_file():
            sample=read(coverage)
            summary.update(util=sample["observed_util_percent"],coverage=sample["coverage"])
    if (root/"ledger.json").is_file():
        from report_compute import operator_ledger
        accounting=operator_ledger(read(root/"ledger.json"),summaries,read(docs/"operator-audit.json"))
        if (root/"telemetry.json").is_file():
            from report_compute import telemetry_panel
            accounting+=telemetry_panel(read(root/"telemetry.json"),read(root/"ledger.json"),summaries)
    else:accounting=""
    prof=root/"profile"/"summary.json"
    sections.append(timing_section(main,controls,summaries,read(prof) if prof.exists() else None))
    if accounting:sections.append(accounting)
    if (root/"sparse-summary.json").is_file():
        from report_compute import kernel_panel
        sections.append(kernel_panel(read(root/"sparse-summary.json")))
    for latency in ("latency-head.json.gz","latency.json.gz"):
        if (root/latency).is_file():
            from report_compute import latency_panel
            sections.append(latency_panel(root/latency))
    if (docs/"cpu-extra-ledger.json").is_file():
        from report_compute import cpu_ledger
        sections.append(cpu_ledger(read(docs/"cpu-extra-ledger.json")))
    ledger=docs/"audit-final"/"ledger.json"
    if ledger.is_file():
        from report_compute import frozen_ledger
        sections.append(frozen_ledger(read(ledger),summaries))
    if (docs/"fold-cpu"/"isolated"/"summary.json").is_file():
        from report_additional import fold_panel
        sections.append(fold_panel(docs/"fold-cpu"))
    sections.append(replay_section(atlas))
    if (docs/"export-precision.json").is_file():
        sections.append(precision_panel(docs/"export-precision.json",primary_rows,root))
    if (docs/"shared-start"/"summary.json").is_file():
        from report_additional import precision_details
        sections.append(precision_details(docs))
    nav=dict(primary="Итог",atlas="Карта",reuse="Повторы",support="Поддержка",price="Биты",
             methods="Метод",runtime="Скорость",replay="Проверка")
    build(args.out,atlas=atlas,phase="CIFAR-100 · MNIST · Fashion-MNIST",nav=nav,before=before,
          after="".join(sections),script=Path(__file__).with_name("report_price.js").read_text(encoding="utf8"))
