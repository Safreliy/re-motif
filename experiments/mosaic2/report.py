"""Build the offline report from committed measurements. Run as a module."""
import json
from pathlib import Path

from .audit import baseline
from .report_data import D, grouped, crosscheck, models, require
from .report_pilot import PRIMARY, pilot, rates
from .report_cost import cost
from .report_macro import macros
from .report_results import main_results, transfer

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'REPORT-MOSAIC-2.html'


def build():
    groups=grouped()
    audit=json.loads((D/'audit.json').read_text())
    crosscheck(groups,audit)
    old=baseline(D/'raw/base')
    require(old==audit['baseline'],'Reference reproduction')
    ms=models()
    require(len(ms)==76,'Run export first')
    first=ms.pop(PRIMARY+(16,4,'local'))
    cover,test=main_results(groups,first,
        'При фиксированной карте в 480 бит обучение банка прошло порог полезности в обеих семьях. '
        'На дальних программах преимущество скромнее, а при удвоении числа индексов исчезает.')
    replay='''<div class="tag">07 &nbsp; / &nbsp; Выводы и воспроизводимость</div>
<h2>Какую конструкцию развивать</h2>
<div class="inset"><b>При ограничении памяти — два индекса строк и граф под радиус задачи.</b> Для локальных фильтров оставить перекрытие B. Для дальних взаимодействий использовать растущий шаг. При общем масштабе ×1 смена B на растущий шаг у строк на W16/L4 снизила дальнюю ошибку с 0,9642 до 0,4957, но повысила локальную с 0,1397 до 0,1976.</div>
<p><b>При приоритете точности на дальних задачах — компактная MLP.</b> У неё NMSE 0,0613 при 512 весах на задачу. Это 2 048 байт в FP32 без заголовка. Для сравнения, у основной библиотеки 256 байт банка и 60 байт на каждую следующую задачу. Сама по себе такая экономия не ускоряет текущее плотное ядро.</p>
<p><b>Следующий эксперимент.</b> Проверить на новых программах раздельные стадии с более дешёвым вторым адресом и сочетание локальных слоёв с растущим шагом. Общий индекс двух стадий сильно ограничивает настройку. Редкие мосты и исправления пока исследованы только на validation. Словарь частых пар в отдельной разведке ухудшил ошибку на обеих семьях.</p>
<h3>Что именно проверено</h3>
<p>Отбор опирается на 1 184 строки validation, подтверждение на 12 480 других строк. Учитываются 230 групп. Команды ниже запускаются из корня репозитория. Подробные инструкции находятся в <code>docs/mosaic2/README.md</code>. Эта страница хранит все свои данные локально.</p>
<pre>python -m experiments.mosaic2.audit_freeze
python -m experiments.mosaic2.audit --out docs/mosaic2/audit.json
python -m experiments.mosaic2.verify_models --full
python -m experiments.mosaic2.report
node experiments/mosaic2/verify_browser.mjs</pre>
<p>Независимый скалярный расчёт сверяет 76 файлов NM2 с контрольными прогнозами и заново вычисляет NMSE по всем 512 запросам выбранной программы. Файлы NM2 включают явное описание графа и три примера. Таблицы памяти приводят минимальный формат M2, в котором граф восстанавливается по заголовку. Полные карты остальных программ сохранены в групповых контрольных точках.</p>
<p class="note">Итоги относятся к двум синтетическим семействам с нечётными учителями и к выбранному алгоритму адаптации. Структурный охват не гарантирует точности. Пять независимых обучений банка дают ограниченную оценку разброса. Биологические механизмы эксперимент не проверяет.</p>'''
    values=dict(COVER=cover,TEST=test,PILOT=pilot(groups,ms,old),BITS=rates(groups)+macros(),
                TRANSFER=transfer(groups,'Удвоение ширины почти не меняет локальную ошибку основной модели. '
                  'На дальних задачах снижение относительно случайного банка при W32/L4 составляет 9,991 % и не достигает порога. '
                  'Удвоение глубины при W16 улучшает дальнюю ошибку, но ухудшает локальную и удваивает карту.'),
                COST=cost(groups),REPLAY=replay)
    html=(HERE/'report_template.html').read_text()
    for k,v in values.items():
        require(html.count(f'<!--{k}-->')==1,k)
        html=html.replace(f'<!--{k}-->',v)
    data=json.dumps([first,*ms.values()],ensure_ascii=False,allow_nan=False,separators=(',',':'))
    html=html.replace('/*GRAPH*/',(HERE/'report_graph.js').read_text()).replace('/*MODELS*/',data.replace('<',r'\u003c'))
    print(f'{len(groups)} groups, {len(ms)+1} networks, {len(html.encode())} bytes')
    return html


if __name__=='__main__':
    OUT.write_text(build(),encoding='utf-8',newline='\n')
