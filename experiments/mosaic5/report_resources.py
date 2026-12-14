"""Interactive hardware and amortization panels. Every sample comes from nvidia-smi."""
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from report_parts import number as fmt


def telemetry(paths):
    runs=[]
    samples=[]
    for path in paths:
        rows=json.loads(path.read_bytes())
        assert rows and all(len(r)==5 and 0<=r[1]<=100 and r[2]>=0 for r in rows)
        dt=[b[0]-a[0] for a,b in zip(rows,rows[1:])]
        assert min(dt)>0
        runs.append([path.stem,rows[0][0],rows[-1][0],len(rows)])
        samples.extend(rows)
    samples.sort()
    return samples,runs


def render(paths,ledger=None):
    samples,runs=telemetry(paths)
    times,util,mem,power,temp=zip(*samples)
    dt=[b-a for a,b in zip(times,times[1:])]
    idle=100*sum(v<10 for v in util)/len(util)
    start=datetime.fromtimestamp(times[0],timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    end=datetime.fromtimestamp(times[-1],timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    active=""
    if ledger:
        log=json.loads(ledger.read_bytes())
        assert log["all"]["samples"]==len(samples)
        assert abs(log["all"]["mean_gpu_pct"]-mean(util))<.01
        active=f' По отсчётам во время выполнения планов средняя загрузка {fmt(log["during_plans"]["mean_gpu_pct"])}%. Выполнение планов заняло {fmt(log["worker_wall_fraction"]*100)}% времени наблюдения.'
    return f'''<section class="section" id="resources">
    <p class="eyebrow">Исполнение · RTX 5070 Ti</p>
    <h2>Загрузка за весь период наблюдения</h2>
    <p class="lead">Средняя загрузка GPU {fmt(mean(util))}%, максимум занятой памяти {fmt(max(mem),0)} МиБ. За {fmt((times[-1]-times[0])/60,1)} мин получено {fmt(len(times),0)} отсчётов. В {fmt(idle,1)}% отсчётов загрузка была ниже 10%.{active}</p>
    <div class="lab hardware">
      <div class="chartsTop"><label>Показатель <select id="measure">
        <option value="1">Загрузка, %</option><option value="2">Память, МиБ</option>
        <option value="3">Мощность, Вт</option><option value="4">Температура, °C</option>
      </select></label><span id="gpuHint"></span></div>
      <canvas id="gpuSeries" width="1200" height="225" aria-label="Телеметрия по всей серии"></canvas>
      <input id="gpuTime" aria-label="Номер отсчёта GPU" type="range" min="0" max="{len(samples)-1}" value="{len(samples)-1}">
      <div id="gpuValues" aria-live="polite"></div>
    </div>
    <p class="small">От {start} до {end} UTC. Измерения nvidia-smi охватывают всё устройство, включая ожидание очереди, загрузку данных, запуск интерпретатора и постороннюю активность. Среднее арифметическое по отсчётам. Медианный шаг {fmt(median(dt))} с, наибольший промежуток {fmt(max(dt))} с. Максимум температуры {fmt(max(temp),0)} °C. Для сравнения, в IV средняя загрузка составляла 60,59%. Состав задач различается.</p>
    <p>Пакетное обучение выполнялось по десяти исходным задачам с общим банком. Для совместного исполнения пространственные вызовы одного уровня собирались в ядра свёртки. После проверки повторяемости выбран детерминированный FP32 без TF32. Все сравнения по архитектуре после смены режима пересчитаны в нём.</p>
    <p>В технических повторах на RTX проверили вывод из двоичных моделей, кэш и устойчивость, затем повторили обучение всех 20 банков и 540 переносов основной матрицы. Последняя тренировка завершилась в 17:53:16 UTC. В 17:53:52 проверка трёх зарегистрированных процессов не обнаружила активных. Дальнейшая проверка архивов и страницы выполнялась на CPU. Журналы остановки находятся в runs/stopped.json и runs/shutdown.json.</p>
    </section>'''


def script(paths,report):
    samples,_=telemetry(paths)
    payload={"samples":samples,"budgets":report}
    return (Path(__file__).with_suffix(".js").read_text()+"\n"+
            'resourcePlots('+json.dumps(payload,separators=(",",":"),allow_nan=False)+');')


CSS="""
.chartsTop{display:flex;gap:1rem;flex-wrap:wrap;align-items:center;justify-content:space-between;margin-bottom:1rem}
.chartsTop select{margin-left:7px}
#gpuHint,#gpuValues{font:.9rem/1.5 var(--mono)}
.hardware canvas{width:100%;height:235px;cursor:crosshair;touch-action:pan-y}
.hardware input{display:block;width:calc(100% - 55px);margin:0 8px 0 47px;accent-color:var(--green)}
#gpuValues{background:#eef5f1;padding:.8rem 1rem;border-radius:8px;margin:16px 0 0}
#budget details{margin:12px 0}
#budget article{padding-top:.65rem}
#costSlider{accent-color:var(--green);width:min(280px,90%)}
#bitPlots .costRow{display:grid;grid-template-columns:minmax(135px,1.2fr) 2fr 94px;gap:12px;padding:6px 0;align-items:center;font-size:.89rem}
.costRow b{text-align:right;font:600 .88rem var(--mono)}
.costRow>div{display:flex;height:16px;background:#e7ece7;border-radius:3px;overflow:hidden}
.costRow i,.legend i{display:inline-block;height:100%;background:#285875}
.costRow i:last-child,.legend i:last-of-type{background:#02826a}
.legend i{height:.7rem;width:.7rem;margin:0 5px 0 12px}
@media(max-width:660px){#bitPlots .costRow{grid-template-columns:98px 1fr 70px;gap:6px;font-size:.78rem}.costRow b{font-size:.76rem}}
"""
