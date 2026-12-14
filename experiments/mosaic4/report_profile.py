"""Numerical tests and timings for different hardware execution modes."""
from collections import defaultdict
from statistics import median

from report_growth import fmt, table, read


def section(source):
    start=read(source/"check.json")
    memory=[fmt(v/2**30,2) for v in start["memory"]]
    files=[]
    for name in ["cifar-100-binary.tar.gz","cifar-10-binary.tar.gz"]:
        d=start[name]
        assert d["sample"]==[256,3,32,32] and d["counts"]==dict(train=50000,test=10000)
        files.append(f'<p>{name} · средние R, G, B на стартовом пакете — '+
                     ", ".join(fmt(x) for x in d["rgb"])+f'. SHA-256 <code>{d["sha256"]}</code></p>')
    p=read(source/"a03/profile.json")
    profiles=[]
    for r in p:
        profiles.append([r["precision"].upper(),r["pack"],r["batch"],r["layout"].upper(),
               r["streams"],"Да" if r["capture"] else "Нет",fmt(r["map_images_s"],0),
               fmt(r["compile_s"]*1000,2),fmt(r["warmup_capture_s"]*1000,2),fmt(r["peak_bytes"]/2**20,1),
               f'{r["rel_l2"]:.2e}'])
    trials=defaultdict(list)
    for r in read(source/"b03/numeric.json"):
        trials[r["precision"],r["pack"],r["batch"]].append(r)
    methods=[]
    for (precision,pack,batch),rows in trials.items():
        assert len(rows)==100
        methods.append([precision.upper(),pack,batch,fmt(median(r["seconds"] for r in rows)*1000,2),
                 fmt(median(r["candidates_h"] for r in rows),0),sum(r["changed"] for r in rows),
                 sum(r["disagree"] for r in rows)])
    maps=read(source/"p05/maps.json")
    cnn=read(source/"p03/capture.json")
    assert len(maps)==60 and all(r["timings"]["eager"]["winner"]==r["timings"]["capture"]["winner"]
           and not r["disagree"] for r in maps)
    duration=[fmt(sum(r["timings"][k]["seconds"] for r in maps),2) for k in ("eager","capture")]
    return f"""
    <details><summary>Входные данные и выбор режима расчёта</summary>
    <p>{start["device"]}, PyTorch {start["torch"]}. При запуске свободно {memory[0]} из {memory[1]} ГиБ. Проверены два архива с 50 000 обучающих и 10 000 тестовых записей в каждом. На устройстве проверен вход 256 × 3 × 32 × 32.</p>
    """+"".join(files)+"""
    <h3>Меняется ли победитель поиска</h3>
    <p>По 100 запусков на исходных задачах, по 32 кандидата. Сравнение с FP32 при группе из восьми карт и пакете до 256 изображений. Показаны медианы длительности поиска и пропускной способности. Последние столбцы — суммарные числа смен победителя и отличий top-1.</p>
    """+table(["Режим","Карт","Пакет","мс","Карт/ч","Смен карты","Смен класса"],methods)+f"""
    <p>В отдельной серии 60 поисков с захватом графа CUDA сохранили карты и прогнозы. Суммарное время обычного поиска {duration[0]} с, с захватом {duration[1]} с. При обучении CNN захват с тензорным шагом AdamW привёл к {sum(r["disagree"] for r in cnn)} расхождениям на {fmt(sum(r["n"] for r in cnn),0)} ответах. Режим подтверждения оставили неизменным.</p>
    <h3>Пилот прямого прохода</h3>
    <p>Здесь одна обработка изображения одной картой считается одним проходом. Скорость в установившемся режиме не включает построение программы и прогрев с захватом. Они указаны отдельно. Последний столбец — относительная ошибка L2 относительно FP32. Для длительности поиска с подгонкой головы используйте предыдущую таблицу.</p>
    """+table(["Режим","Карт","Пакет","Порядок","Потоки","Захват","Проходов/с","Сборка, мс","Прогрев, мс","МиБ","Ошибка"],profiles)+"</details>"

