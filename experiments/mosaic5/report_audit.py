"""Human-readable independent replay and inner-confirmation results."""
from report_parts import table,number as fmt
from report_results import interval, delta, EFFECTS


def confirmation(data):
    assert data["scope"]=="confirm" and data["jobs"]==120 and data["predictions"]==60000
    methods=data["methods"]
    effects=data["effects"]
    audit=data["integer_audit"]
    assert audit["unique_queries"]==1000 and audit["paired_supports"]==120
    labels=[]
    for group,title in (("reused_seeds","Банки 0–2"),("new_seeds","Банки 3–4")):
        item=audit[group]
        labels.append([title,fmt(item["n_per_method"],0),
                       fmt(item["hard_pct"]["spatial_static"],3),fmt(item["hard_pct"]["spatial_growth"],3),
                       fmt(item["effects_pp"]["growth_spatial"],3,True)])
    rows=[]
    for variant,slug,effect in (("Связи","spatial","growth_spatial"),("Изоляция","local","growth_local")):
        a,b=(methods[slug+"_static"],methods[slug+"_growth"])
        diff=effects[effect]
        assert abs(diff["mean"]-(b["mean"]-a["mean"]))<1e-6
        rows.append([variant,fmt(a["mean"],3),fmt(b["mean"],3),delta(diff),interval(diff["ci95"])])
    return f'''<section class="section" id="confirmation"><p class="eyebrow">q01 · контроль до официального теста</p>
      <h2>Проверка на скрытой части train</h2>
      <p class="lead">Проверку выполнили один раз, после закрытия рейтинга. Взяли по 100 других изображений каждого класса двух прежних категорий. Получили 60 000 оценок на 1 000 изображениях, с пятью банками и тремя поддержками.</p>
      {table(["Устройство","База, %","Рост, %","Рост − база, п.п.","ДИ 95%"],rows)}
      <p>Для сравнения, в рейтинге a27 на прежних изображениях рост уступил базе 0,474 п.п. Здесь связи при базовой библиотеке дали {delta(effects["space_base"])} п.п., при росте {delta(effects["space_growing"])} п.п. Разность между этими двумя эффектами {delta(effects["interaction"])} п.п.</p>
      {table(["Описательный срез","Прогнозов на метод","База со связями, %","Рост со связями, %","Δ, п.п."],labels)}
      <h3>Сохраняется ли знак эффекта внутри категории?</h3>
      <p>На первой валидационной задаче c10 при тех же трёх банках и поддержках замена оценочных кадров изменила разность «рост − база» с −0,652 п.п. в a27 до +0,756 в q01. В обеих группах банков, чётных и нечётных, знак поменялся. На c11 уже в a27 группы разошлись (+0,267 и −1,422 п.п.). Нечётная группа здесь состоит из одного банка. Прогноз об устойчивой специализации не подтвердился.</p>
      <p>На всех пяти банках q01 прирост c10 составил +0,413 п.п., разность c11 равна −1,133 п.п. Подгруппы q01 перекрываются. Это два среза CIFAR-100, обозначение c10 здесь не относится к CIFAR-10. Подробности в audit_specialization.json.</p>
      <p class="small">Поддержки и первые три банка использовались при выборе. Банки 3 и 4 добавили после выбора. В IV эти отложенные изображения входили в валидацию. По результату q01 архитектуру не меняли.</p>
    </section>'''


def retraining(runs):
    """Recount the published holdout-free runs, not archive inference."""
    import json
    rows=[]
    observed=set()
    for digit,title,total in (("0","Банки исходных задач",20),("1","Перенос 2×2 на K100",540)):
        jobs=0
        bad=0
        blocks=[]
        for path in sorted(runs.glob("r"+digit+"[0-4].compare.json")):
            report=json.loads(path.read_bytes())
            assert path.name==report["plan"]+".compare.json"
            checks=report["rows"]
            assert len(checks)==report["jobs"]
            mismatches=0
            for row in checks:
                key=(digit,row["id"])
                assert key not in observed
                observed.add(key)
                assert row["checks"]
                mismatches+=int(not all(row["checks"].values()))
            assert report["mismatch_count"]==mismatches
            jobs+=len(checks)
            bad+=mismatches
            blocks.append(report["plan"])
        assert jobs<=total
        rows.append([title,", ".join(blocks) or "—",str(total),str(jobs),str(bad)])
    return table(["Этап","Планы","Запланировано","Воспроизведено","Расхождения"],rows,[0,1])


def replay(index,js,runs):
    plans=index["plans"]
    stages=[("q01","Подтверждение"),("t100m","K100 · матрица"),("t100v","K100 · контроли V"),
            ("t100b","K100 · прочие"),("t020","K20"),("t500","K500 · C10"),("t000","Весь train")]
    rows=[]
    for prefix,name in stages:
        group=[p for k,p in plans.items() if k.startswith(prefix)]
        if not group:
            continue
        fields=[]
        for key in ("cpu","gpu"):
            checks=[p[key]["summary"] for p in group]
            n=sum(c.get("inputs",0) for c in checks)
            changed=sum(c.get("changed",0) for c in checks)
            maps=sum(c.get("models",0) for c in checks)
            fields.extend([fmt(maps,0) if n else "—",fmt(n,0) if n else "—",fmt(changed,0) if n else "—"])
        rows.append([name,fmt(sum(p["models"] for p in group),0),fmt(sum(p["inputs"] for p in group),0),*fields])
    test=[p for k,p in plans.items() if k.startswith("t")]
    models=sum(p["models"] for p in test)
    inputs=sum(p["inputs"] for p in test)
    archive_bytes=sum(p["bytes"] for p in test)
    stream_bytes=sum(p["stream_bytes"] for p in test)
    exact=sum(p["gpu"]["summary"].get("exact_logits",0) for p in test)
    gpu_models=sum(p["gpu"]["summary"].get("models",0) for p in test)
    cpu_totals=[p["cpu"]["summary"] for p in test if p["cpu"]["summary"]["models"]]
    cpu_models=sum(p["models"] for p in cpu_totals)
    cpu_inputs=sum(p["inputs"] for p in cpu_totals)
    cpu_changed=sum(p["changed"] for p in cpu_totals)
    cpu_error=max(p["max_abs"] for p in cpu_totals)
    coverage=[]
    for group,name in (("both","CPU и RTX"),("cpu_only","Только CPU"),("gpu_only","Только RTX"),("neither","Нет повтора")):
        a,b=(sum(v["coverage"][group][field] for v in test) for field in ("models","inputs"))
        coverage.append([name,fmt(a,0),fmt(b,0)])
    assert all(p["raw_verified"] and p["streams_verified"] for p in plans.values())
    assert js["mismatch"]==js["gpuMismatch"]==0
    spatial=[p["cpu"]["methods"][m] for name,p in plans.items() if name.startswith("t100m")
             for m in ("frequency","static")]
    assert sum(v["inputs"] for v in spatial)==420000
    assert sum(v["models"] for v in spatial)==270
    assert sum(v["changed"] for v in spatial)==0
    k100=[p["cpu"] for k,p in plans.items() if k.startswith("t100")]
    assert len(k100)==15 and all(v["complete"] for v in k100)
    assert sum(v["summary"]["inputs"] for v in k100)==2730000
    assert sum(v["summary"]["models"] for v in k100)==1755
    assert sum(v["summary"]["changed"] for v in k100)==0
    max_logit=max(v["summary"]["max_abs"] for v in k100)
    assert cpu_changed==1 and plans["t500m3"]["cpu"]["summary"]["changed"]==1
    assert cpu_inputs==8320000 and gpu_models==exact==2640
    return f'''<section id="replication" class="section">
        <p class="eyebrow">Проверяемость · независимые пути исполнения</p>
        <h2>Совпадают ли прогнозы после упаковки?</h2>
        <p class="lead">В архиве официального теста {fmt(models,0)} моделей для {fmt(inputs,0)} предсказаний. Для каждой записи сверены байтовые длины и хеши модели, параметры запуска и хеш исходного файла прогнозов. При экспорте декодировали все модели. Для V требовалось точное совпадение карты и ядер, для NM4 — успешная сборка вычислений. В число повторных предсказаний входят только фактические вычисления на изображениях. В таблице «смены» — расхождения top-1 с исходной записью RTX после повторного вычисления из бинарной модели.</p>
        {table(["Этап","Карт и моделей","Прогнозов","CPU · карт","Прогнозов","Смены","RTX · карт","Прогнозов","Смены"],rows)}
        <h3>Три разные проверки</h3>
        <p><b>Расчёт по сохранённым ответам.</b> На объединённом дереве скрипт audit_finish.py сверил комплектность, заново прочитал исходные NPZ и пересчитал таблицы. Все 4 290 заданий присутствуют ровно по одному разу. Файлы проверки и её итог сохранены в docs/mosaic5/audit_final.json и audit.md (82c9c67c). Этот шаг не требует вычислений нейросети.</p>
        <p><b>Запуск упакованных моделей.</b> На CPU повторно запустили {fmt(cpu_models,0)} моделей и получили {fmt(cpu_inputs,0)} прогнозов. Из них с исходным классом RTX совпало {fmt(cpu_inputs-cpu_changed,0)} прогнозов. Максимум абсолютного отклонения логита на всём охвате CPU составил {cpu_error:.4g}. На RTX проверяли только V, все четыре ветви и четыре контроля.</p>
        <p class="note"><b>Одна смена класса без изменения точности</b>На кадре № 5032 CIFAR-10 с меткой «птица» локальная база K500 (банк 3, поддержка 2) на RTX предсказала «самолёт», а на CPU — «корабль». В исходном журнале разрыв этих логитов составил 0,00000262. Оба ответа неверны. Число верных ответов совпало для всех моделей. Официальные оценки рассчитаны по исходным ответам RTX. Запись расхождения находится в codec-cpu/t500m3.json.</p>
        <p><b>Повтор обучения.</b> При проверке воспроизводимости заново обучали банки или выполняли перенос по исходному расписанию с теми же данными. Для сверки параметров и карт повторно открывать официальный тест не требуется. Эта проверка отделена от повторного вывода из архивов.</p>
        {retraining(runs)}
        <p class="small">Засчитаны только опубликованные сверки планов r00–r04 и r10–r14. Для переноса с банками 0–2 брали сохранённые общие веса, с банками 3–4 использовали проверенные повторы. Сравнивали подписи параметров, карты и порядок обучающих примеров. Тестовые изображения в повтор обучения не включались.</p>
        <p>В 324 повторах с исходными банками восстановили 19 906 560 адресов за окно голосования и 497 664 итоговых адреса. Отдельно 216 повторов с заново обученными банками дали 13 271 040 и 331 776 адресов. На 4 252 и 2 944 позициях соответственно оказалось несколько лидеров по частоте. Выбирали последнего из встретившихся лидеров. Проверка model_replica.py восстановила итоговые карты без расхождений.</p>
        <h3>Механизм и воспроизведение решений</h3>
        <p>В отдельной проверке эталонный интерпретатор рекурсивно вычислял вложенные определения. Их сравнили с развёрнутыми вычислениями на всех 540 картах матрицы K100 по два входа на карту. Получилось 960 проверок на 16 изображениях CIFAR-100 и 120 проверок на двух изображениях CIFAR-10. На этих 1 080 вычислениях не разошёлся ни один класс. В FP64 максимальная разность логитов не превысила 7,11·10⁻¹⁵, производных 3,38·10⁻¹⁴, суммы градиентов повторных применений на двух сетках 8,00·10⁻¹⁵. Подробности в reference_summary_t100m.json.</p>
        <p>Для контроля декодирования на CPU пересчитаны все 2 730 000 ответов 1 755 моделей K100. Классы совпали с RTX во всех случаях, максимум абсолютной разности логитов {max_logit:.3g}. Сюда входят 420 000 ответов основной пространственной пары на 270 картах, а также обе локальные ветви и все контрольные модели. Проверки эталонным интерпретатором в это число не входят.</p>
        <h3>Охват без двойного счёта</h3>
        <p>Разделим записи официального теста по устройствам, на которых после экспорта повторно вычислено решение. Один прогноз — один пример для одной обученной модели. Если проверены оба устройства, запись учитывается только в первой строке. Проверка на скрытых данных q01 исключена.</p>
        {table(["Повтор из двоичной модели","Моделей","Прогнозов"],coverage)}
        <p>Двоичные потоки до упаковки занимают {fmt(stream_bytes,0)} байт. Итоговые ZIP для официального теста с индексами и метаданными занимают {fmt(archive_bytes,0)} байт. Внутри одного ZIP одинаковые потоки по хешу записаны один раз. В разных архивах самостоятельные копии возможны. Объём поставки отделён от цены одной модели при переносе.</p>
        <p>Отдельная проверка model_deployment.py охватила все 2 640 карт V. Для контролей сверены условия переноса. Например, при изменении только карты сохранены начальные параметры головы, а при освобождении весов сохранён выбор портов соответствующей ветви роста.</p>
        <p>При повторе на том же GPU побайтно совпали все логиты V у {fmt(exact,0)} из {fmt(gpu_models,0)} проверенных моделей. На CPU порядок суммирования и библиотеки отличаются. Прочерки обозначают отсутствие проверки, а не ноль расхождений. Отдельные записи содержат ID, истинный и оба предсказанных класса, отрыв исходных логитов.</p>
        <h3>Как проверить пилоты</h3>
        <p>В docs/mosaic5/architecture.md, раздел «Восстановление пилотных карт без временных файлов», приведены команды сверки. По experiments/mosaic5/model_pilot.npz восстановлены 504 из 504 жёстких карт. Совпали шесть результатов повторных проверок — поиск в a16, повторное использование в a17, согласование в a20 и a25, эталон a17 и замены типов a27. В архив вошли адреса портов, маски кандидатов, параметры головы и поправки к весам для a16. Логиты поиска и состояние оптимизатора отсутствуют, поэтому продолжить поиск с сохранённого шага нельзя.</p>
        <p>Для проверки хешей пилотных карт данные CIFAR не нужны. Для повторения эталонных вычислений на изображениях требуются исходные бинарные архивы CIFAR, включая оба набора для итоговой матрицы. Для интерактивной проверки примеров на этой странице достаточно самого HTML.</p>
        <p>Браузер самостоятельно вычисляет свёртки и градиенты из встроенных потоков. В панели «Связь» производная выбранного логита по весу канала суммирует все его применения. На 48 проверках валидационных карт a27/b11 максимальное расхождение с центральной разностью составило 1,56·10⁻¹⁰. На {js["models"]} картах проверено {js["n"]} ответов с учётом вмешательств. Все классы совпали с эталоном CPU, на исходных изображениях также с RTX. Максимум модуля расхождения логитов с CPU {js["logitError"]:.3g}, производной по входу {js["gradError"]:.3g}.</p>
        <p>Отдельно проверены видимые элементы трассы для примеров № 242 из c12 и № 21 из CIFAR-10. Скрипт reference_html.py сопоставил интерфейс с PyTorch FP64 для трёх вариантов модели и уровней L1, L3, L6. Совпали 18 переходов, 46 080 цветовых отметок повторного использования и 2 333 метки предков. У подписи с четырьмя десятичными знаками максимальная ошибка округления составила 4,94·10⁻⁵. Все 54 подписи производных и линейных оценок совпали после округления. Полная производная в браузере отличалась от autograd максимум на 3,33·10⁻¹⁶.</p>
        <p class="small">Манифест и двоичные модели лежат в docs/mosaic5/codec/. Сверка реальных решений использует журналы codec-cpu и codec-gpu. Сборка страницы и проверки описаны в docs/mosaic5/report-reproduce.md. Для просмотра страницы нужен современный браузер с JavaScript.</p>
    </section>'''


def provenance(runs,index):
    import hashlib
    import json
    import re
    stages=json.loads((runs/"stages.json").read_bytes())
    hashes=set()
    for name,entry in index["plans"].items():
        if name=="q01":
            continue
        plan=json.loads((runs/(name+".plan")).read_bytes())
        payload=json.dumps(plan["jobs"],sort_keys=True,separators=(",",":")).encode()
        assert hashlib.sha256(payload).hexdigest()==stages[name]["sha256"]
        assert entry["models"]==stages[name]["rows"]==len(plan["jobs"])
        assert plan["deterministic"]
        hashes.add((plan["freeze_commit"],plan["splits"],plan["test_sha256"]))
    assert len(hashes)==1
    freeze,split,test=next(iter(hashes))
    assert re.fullmatch("[0-9a-f]{7,40}",freeze)
    assert all(re.fullmatch("[0-9a-f]{64}",h) for h in (split,test))
    return f'''<section class="section" id="locks">
      <p class="eyebrow">Воспроизводимость · контрольные суммы</p>
      <h2>Фиксация до открытия теста</h2>
      <p>В планах официального теста указана одна ревизия решений. Для каждого представленного архива сверен контрольный хеш списка заданий, заданного до подтверждения. Исполнено {len(index["plans"])-int("q01" in index["plans"])} из {len(stages)} запланированных пакетов.</p>
      <div class="numbers"><b>Коммит фиксации</b> {freeze}<br>
      <b>Разбиение train · SHA-256</b> {split}<br><b>Индексы test · SHA-256</b> {test}</div></section>'''
