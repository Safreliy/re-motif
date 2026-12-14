"""Summarize the source-only growth logs, including rejected proposals."""
from html import escape
from statistics import mean
import json


def read(path):
    return json.loads(path.read_text())


def fmt(x,n=2):
    return f"{x:,.{n}f}".replace(","," ").replace(".",",")


def table(cols,rows):
    def cells(tag,items):
        return "<tr>"+"".join(f"<{tag}>{escape(str(i))}</{tag}>" for i in items)+"</tr>"
    return ('<div class="scroll"><table><thead>'+cells("th",cols)+'</thead><tbody>'+
            ''.join(cells("td",r) for r in rows)+'</tbody></table></div>')


def source_info(source):
    info=[]
    for architecture,filename in [("SP","f01"),("DAG","h01")]:
        jobs=list(map(json.loads,(source/(filename+".jsonl")).open()))
        for growth in [True,False]:
            chosen=[r for r in jobs if r["config"]["grow"]==growth]
            assert len(chosen)==5
            gens=[p for r in chosen for p in r["log"]]
            candidates=[p for g in gens for p in g["proposals"]]
            kept=[p for p in candidates if p["accepted"]]
            info.append([architecture+(" · рост" if growth else " · база"),
              len(candidates),sum(g["distinct"] for g in gens),len(candidates)-len(kept),len(kept),
              sum(p["delta_penalized"]>0 for p in kept),sum(g["forced"] for g in gens),
              fmt(mean(r["seconds"] for r in chosen),3)])
    return table(["Серия","Предложено","Различных¹","Отказ","Принято","Из них с Δ > 0",
                  "Без выигрыша²","с / словарь"],info)


def validation(rank):
    labels={1:"Базовые пути",2:"64 предложения",3:"1 500 шагов",4:"Ridge 0,01",
            5:"Пространственная схема",6:"Сетка",7:"Свободный DAG"}
    rows=[]
    for item in rank["ranking"]:
        slot=item["slot"]
        rows.append([slot,labels[slot],fmt(item["arms"]["free_grow"],3),
                     fmt(item["arms"]["free_static"],3),fmt(item["paired_mean"],4),
                     fmt(item["delta"]["mean"],3)])
    return """<h3>Выбор на двух категориях train</h3>
    <p>Для каждого слота сравнивали обе ветви на одних и тех же c10 и c11 из CIFAR-100. В каждой ветви пять инициализаций и три поддержки на категорию, K = 100. Ранжирование по среднему двух ветвей защищает от отбора по самой большой разности. После семи слотов выбор закрыли.</p>"""+table(
        ["Слот","Поиск","Рост, %","База, %","Среднее, %","Δ, п.п."],rows)+"""
    <p>Выбран слот 5. Слот 7 до открытия тестовых меток закрепили как отдельное вторичное сравнение. Протокол f3a7d51, ранжирование bf3c315, фиксация 805de88, выпуск индексов 970e2c0.</p>"""


def growth(source,damage):
    rows=[]
    for k,mode in [("spatial","SP"),("dag","DAG")]:
        p=damage["summary"][k]["mean_percent"]
        for op,label in [("swap","Перестановка"),("bypass","Обход")]:
            rows.append([mode,label,fmt(p["base"][0]),fmt(p[op][0]),fmt(p[op][1]),
                         fmt(p[op][1]-p["base"][0])])
    return """
    <p>У каждой исходной библиотеки 64 примитива и 192 строки коэффициентов. На каждом из двух переходов между фазами обучения алгоритм берёт фрагменты у карт из верхней половины рейтинга на отложенной части исходных задач. Он предлагает 16 вариантов и оставляет четыре различных определения. На втором переходе в новые типы уже входят составные типы первого поколения.</p>
    <div class="grid"><div><h3>Раскрытие одного вызова</h3>
    <p>Выходной порт примитива обращается к строке таблицы. Он умножает входные скаляры на коэффициенты, суммирует, прибавляет последнее число строки и применяет ReLU. Общий выход вычисляется один раз. Повторное использование строки суммирует градиенты от всех её вызовов, патчей и исходных задач.</p>
    <p>Примитивы имеют формы 4→4, 2→2, 1→2, 3→2, 4→1 и 4→3. В этих сериях предложения с ростом ограничены интерфейсом 4→4. Среди изменений есть пропуск, перестановка портов, дублирование, ветвление со слиянием и удаление связи.</p></div>
    <div><h3>Где остаётся ограничение</h3>
    <p>В основном варианте SP начальные группы 2×2 берутся из одного канала. Следующая стадия смешивает каналы и добавляет пропуски. Это пространственный шаблон. Во вторичной паре DAG каждый входной порт может выбрать любого предшественника. Возможны слияния, повтор источника и прямой выход из ранней вершины.</p>
    <p>Для DAG пределы на патч составляют 48 вызовов после раскрытия, 12 уровней и 1 024 MAC. Генератор следит, чтобы все входы и вызовы имели путь к выходу. Путь в структуре не гарантирует ненулевой отклик ReLU для данного снимка.</p></div></div>
    <h3>Что прошло отбор</h3>
    <p>Оценка на десяти исходных задачах равна средней доле верных ответов за вычетом 10⁻⁶ за оценочный бит и 10⁻⁵ за MAC на патч. Для поиска применяли приближение по 8 бит на индекс. Итоговый размер измерен по файлам. Статический контроль тратил тот же бюджет на изменения размещений базовых типов.</p>
    """+source_info(source)+"""
    <p class="note">¹ Сумма числа различных предложений внутри отдельных раундов. ² Число раундов из десяти, где у всех принятых вариантов изменение с учётом штрафов было неположительным. Отбор по абсолютной оценке с обязательной квотой может пропустить ухудшивший результат вариант. Квота сохраняет разнообразие определений, но не гарантирует их полезность. Время включает обучение общего словаря и отбор на source.</p>
    <h3>Родословная и места повторного использования</h3>
    <div class="toolbar">
    <label>Семейство <select id="family"><option value="spatial">SP</option><option value="dag">DAG</option></select></label>
    <label>Инициализация <select id="l-seed"></select></label>
    <label>Срез <select id="l-split"></select></label>
    </div>
    <details><summary>Все предложения и причины отклонения</summary>
    <label>Поколение <select id="l-round"><option value="1">Первое</option><option value="2">Второе</option></select></label>
    <div id="l-candidates"></div>
    <p>Таблица реагирует на выбор семейства и инициализации. Рейтинг задан оценкой всей карты. В последней колонке показано изменение оценки в п.п. относительно исходного варианта данного предложения. «Источник» указывает задачу и номер первого узла. Раскройте дочерние вызовы, чтобы увидеть номера локальных портов, начиная с входов 0–3. Кнопка с ID открывает принятый тип.</p>
    <p>¹ Оценочные биты при отборе, включая новую запись. Показано число обязательных размещений при испытании кандидата на исходной задаче и MAC на патч. При переносе размещения свободны.</p></details>
    <div id="l-table"></div>
    <label>Тип для разбора <select id="l-type"></select></label>
    <div id="l-detail"></div>
    <p class="note">ID локален для каждого словаря. Слева в родословной показаны дочерние типы, записанные в определении. Δ — изменение оценки на исходных задачах с учётом штрафа в п.п. Уровень входа равен единице плюс максимальная глубина входных скаляров. На переносе суммируются три поддержки. Каждое размещение повторяется в 64 патчах. В столбце «Внутри» учтены вызовы через другие типы.</p>
    <h3>Что ломается при замене компонента</h3>
    <p>Отдельная диагностика только на c10 и c11 из train CIFAR-100. Сначала переставили идентификаторы по циклу внутри каждого поколения. В другом опыте заменили составные вызовы прямой передачей входов. Карту заново не выбирали. Затем сравнили прежнюю голову с заново подогнанной на той же поддержке.</p>
    """+table(["Схема","Изменение","До, %","Старая голова, %","Новая голова, %","Δ после подгонки, п.п."],rows)+"""
    <p>Резкое падение со старой головой показывает её зависимость от конкретных признаков. После повторной подгонки на этих двух категориях средняя точность почти восстанавливается. При обходе часть входов теряла достижимость, поэтому этот контроль дополнительно меняет покрытие пикселей.</p>"""


def proposals(source):
    """Recover proposed definitions including rejected alternatives."""
    branches={}
    for mode,file in (("spatial","f01"),("dag","h01")):
        for item in map(json.loads,(source/(file+".jsonl")).open()):
            if not item["config"]["grow"]:
                continue
            records=[]
            for stage in item["log"]:
                ranked=sorted(stage["proposals"],key=lambda r:(-r["score"],r["index"]))
                seen=set()
                for idx,r in enumerate(ranked):
                    definition=r["type"]
                    signature=json.dumps(definition,sort_keys=True)
                    duplicate=signature in seen
                    assert (not duplicate and len(seen)<4)==r["accepted"]
                    seen.add(signature)
                    records.append(dict(generation=stage["generation"],rank=idx+1,index=r["index"],
                        op=r["op"],donor=f'c{r["source_task"]:02} · {r["source_pos"]}',
                        identity=r.get("id") if r["accepted"] else None,duplicate=duplicate,
                        nodes=definition["nodes"],out=definition["out"],
                        calls=r["placements"],bits=r["bits_proxy"],mac=r["mac_patch"],
                        score=round(100*r["score"],6),delta=round(100*r["delta_penalized"],6)))
                assert len(seen)==stage["distinct"]
            branches[f'{mode}/{item["seed"]}']=records
    assert len(branches)==10 and all(len(value)==32 for value in branches.values())
    return branches

