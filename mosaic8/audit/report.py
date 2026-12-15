"""Generate the stand-alone report from independent audit summaries."""
import argparse
import json
from pathlib import Path

from . import exploration, judgment, browser
from .layout import cards, e, fig, forest, num, page, table

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / "results" / f"{name}.json").read_text(encoding="utf8"))


def chapter_a():
    measurements = read("decomposition")
    rows = []
    for data in measurements:
        for t in data["trials"]:
            rows.append(("FP" + data["dtype"][-2:],
                         str(t["width"]) + (" по активности" if t["grouping"] != "contiguous" else ""),
                         f'{t["layer_max"]:.3g}', f'{t["worst_layer_rms"]:.3g}',
                         f'{t["embedding_max"]:.3g}', f'{t["score_max"]:.3g}', t["changed"]))
    matrix = table(["Формат", "Группа", "max |ΔFFN|", "max RMS", "max |ΔCLS|",
                    "max |Δcos|", "Перестановки¹"], rows)
    return f"""
    <p>В каждом из 24 слоёв выделяем группы S по промежуточной оси из 4096 нейронов.
    На входе берём одни и те же координаты строк матрицы и смещения,
    на выходе — соответствующие столбцы. Нелинейность остаётся внутри пары.</p>
    <pre>fₛ(x) = W_out[:, S] · GELU(W_in[S, :] · x + b_in[S])
FFN(x) = b_out + Σₛ fₛ(x)
y = LayerNorm(x + FFN(x))    # режим eval</pre>
    <p>Внешнее смещение добавляется один раз. Любое разбиение без пропусков и
    пересечений в точной арифметике сохраняет сумму. Порядок операций в машинной
    арифметике влияет на округление. Само разбиение сохраняет число параметров.</p>
    <h3>Что изменилось после сборки</h3>
    <p>Диагностика на 8 коротких запросах и 16 текстах даёт 128 оценок
    косинуса на вариант. Независимая сортировка каждой матрицы воспроизвела
    сохранённый порядок всех документов. При меньших зазорах между оценками
    на полном корпусе возможны перестановки.</p>
    {matrix}
    <p class="muted">¹ Число позиций с изменившимся ID из 128.
    Для FFN взяты наибольшие абсолютная и среднеквадратичная ошибки среди 24 слоёв.
    ΔCLS относится к координатам итогового вектора. Сравнение внутри каждой точности.
    Без пометки об активности группы состоят из соседних нейронов.</p>
    """


def dev_chapters():
    return [("overview", "Выводы", "Предварительные результаты", "Что показал отбор на dev", exploration.overview_dev()),
            ("design", "Протокол", "Дизайн эксперимента", "Как отделить домен от языка", exploration.design()),
            ("extract", "A · Блоки", "A / Извлечение", "Сохраняется ли функция слоя?", chapter_a() + exploration.real_a(read("real_a")) + exploration.diagnostics(read("diagnostic"))),
            ("bank", "B · Банк", "B / Повторное использование", "Сколько функций можно объединить?", exploration.bank(read("bank")) + exploration.extra_bank(read("bank5")) + exploration.discrete(read("discrete")) + exploration.shuffle_dev(read("probes"))),
            ("domain", "C · Обучение", "C / Специализация", "Что дают адреса и частные параметры?", exploration.selection_dev(read("selection")) + exploration.domain_dev(read("domains")) + exploration.equal_budget(read("equal")) + exploration.packed_dev(read("ce6r"), read("packing")) + exploration.ridge(read("ridge")) + exploration.factor_dev(read("factorial")) + exploration.freeze_dev(read("early")) + exploration.replicas(read("replicas")) + exploration.deep_dev([("CE10r", read("ce10r")), ("CE11r", read("ce11r"))])),
            ("speed", "D · Скорость", "D / Инференс", "Как меняется стоимость запроса?", exploration.speed_dev(read("speed"), read("combos")) + exploration.repeated_speed(read("d8a"), read("d8b")) + exploration.speed_analysis(read("d6"), read("d7")) + exploration.length_dev(read("probes")) + exploration.d11_dev(read("d11")) + exploration.sustained(read("energy")) + exploration.steady_repeats(read("steady")) + judgment.repeated_d(read("repeat_D")) + exploration.combined_energy(read("combo_energy")) + judgment.repeated_maps(read("repeat_cards")) + exploration.d14_dev(read("d14"))),
            ("transfer", "E · Перенос", "E / Второй домен", "Можно ли вернуться к прежней выдаче?", exploration.swap_dev(read("domains")) + exploration.drift_dev(read("rebuild_dev")) + exploration.reindex(read("reindex_dev")) + "<h3>Переиндексация для основных карт на dev</h3>" + judgment.reindexing(read("primary_reindex")) + "<p>Изменение к фиксированному индексу на FiQA составило −0,007006. Верхняя граница парного интервала +0,00000269. Ноль лежит внутри интервалов на обоих корпусах. Эти дополнительные запуски не меняли выбор основных карт.</p>" + exploration.influence(read("post"), read("interaction")) + exploration.matched_dev(read("cross_dev")) + exploration.matched_addresses(read("ce5r_addresses")) + exploration.long_queries(read("stress")) + exploration.final_stress(read("finalstress")) + exploration.challenge_dev(read("probes")) + exploration.balanced_language(read("language"))),
            ("storage-cost", "Байты", "Бюджет хранения", "Сколько стоит следующий домен?", exploration.actual_storage(read("delivery")) + exploration.ledger(read("ledger"))),
            ("app", "Поиск", "Локальное применение", "Как переключать карты и индексы", exploration.application(read("cli")) + exploration.interactive(read("interactive")))]


def chapters():
    dev = dev_chapters()
    ce, d, b = read('ce_test'), read('d_test'), read('b3_test')
    if any(data['split']!='test' for data in (ce,d,b)):
        raise ValueError('expected official data')
    lead = [
        ('overview','Выводы','Итог · тест','Что можно менять без нового индекса?', judgment.overview(ce,d,read("sensitivity"))),
        ('design','Протокол','Дизайн эксперимента','Как отделить домен от языка',exploration.design()+judgment.seal(read("gate"))),
        ('tested','Карты','C + E / Основное сравнение · тест','Какой ценой выросло качество?',
         judgment.specialization(ce)+judgment.primary_language(ce)+judgment.controls(ce)
         + '<p>На FiQA дополнительный 12-слойный вариант CE11r axes показывает 0,41118 при 181 907 байтах. '
           'Это отдельный разведочный результат. Он не заменяет выбранную до теста карту CE12. '
           'Q2-поправки без адресов CE6r занимают 25 677 байт, прирост к их собственной '
           'версии FP16 равен 0,00398. При множестве сравнений этот эффект требует независимого повтора.</p>'),
        ('accelerated','Ускорение','D / Основное сравнение · тест','Сколько качества стоит ускорение?',
         judgment.speed_test(d)+exploration.combined_quality(d,'test')+browser.panel(ce,d)
         + '<p>На FiQA сочетание карты с подрезкой даёт +0,01724 nDCG и +0,01288 Recall к BGE. '
           'На PG изменения этих двух метрик имеют разные знаки. Снижение полноты поиска '
           'важно учитывать даже при выполнении порога по nDCG.</p>'),
        ('secondary','Адреса','B3 + E / Вторичные гипотезы · тест','Удалось ли выбрать нужную функцию?',
         judgment.bank_control(b,b['shuffle'])
         + '<p>На FiQA заданный в дополнении порог к начальной карте пройден, но результат '
           'согласуется и с перестановкой кандидатов, и с BGE. Восстановление точности '
           'относительно неудачной исходной карты не доказывает превосходства над BGE.</p>'
           '<h3>Подмена карт и возврат</h3>'
         + judgment.transfer(ce)
         + '<p>Сумма двух разностей на EN положительна и её интервал исключает ноль. '
           'По отдельности обе составляющие имеют интервалы, включающие ноль. '
           'Почти такой же результат со случайными адресами допускает объяснение '
           'за счёт обученных коэффициентов.</p>'),
        ('reindex','Индексы','Тест / 12 переиндексаций','Стоит ли менять векторы документов?',
         judgment.reindexing(read('reindex_test'))
         + '<p>На FiQA перестройка с обеими картами снижает и nDCG@10, и Recall@50. '
           'Для основной карты потеря nDCG равна 0,01060, для LoRA она составляет 0,01334. '
           'На PostgreSQL интервалы изменений nDCG в обоих случаях включают ноль. '
           'Для проверенных профилей сохраняем исходный индекс и меняем только кодировщик запросов.</p>'),
        ('baselines','BM25 и Ridge','Контроли / Тест','Что дают простые методы?',
         judgment.search_controls(read('aux_test'))
         + '<p>При добавлении BM25 к основным картам nDCG достигает 0,62716 на PG и 0,41575 на FiQA. '
           'Параметры смешивания определены на dev. Когда обе системы используют BM25, '
           'прирост от замены BGE на карту составляет +0,00750 на PG и +0,01382 на FiQA. '
           'Только на FiQA интервал этого сравнения исключает ноль. Эффект относится '
           'к карте целиком, включая обученные коэффициенты. Дополнительные затраты '
           'лексического поиска не входят в замеры ускорения энкодера.</p>'),
        ('cases','Примеры','Тест / По отдельным вопросам','Где изменился первый результат?',judgment.case_panel(read('cases')))]
    return lead + dev[2:] + [
        ("review", "Проверка", "Повторяемость", "Что удалось повторить с нуля?",
         judgment.validation(read("clean")) + '<h3>Время и энергия всей очереди</h3>' + judgment.monitoring(read("timeline")) + judgment.closure(read("closure")))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE.parents[1] / "REPORT-MOSAIC-8-BGE-M3.html")
    args = parser.parse_args()
    html = page("Поиск по PostgreSQL и FiQA на RTX 5070 Ti. Измеряем, что дают общий банк функций, доменные карты и физическое сокращение FFN.",
                chapters(), "BAAI/bge-m3 · 5617a9f61b028005a4858fdac845db406aefb181 · RTX 5070 Ti")
    args.out.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
