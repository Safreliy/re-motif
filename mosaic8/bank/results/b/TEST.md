# B3 · Проверка после фиксации

Выбор по dev сохранён в `mosaic8/results/frozen.json` (SHA256 `db2c4f387c634189172101915a12c1d98a58b699a55a785b6dee6c8d43ac152f`). Все поля четырёх спецификаций из `b3_selection.json` и `b3_shuffle.json` совпали. Контрольные суммы `pg-qrels.jsonl` и заново собранной из fiqa.zip тестовой разметки FiQA совпали с `unlock.json`. В 18 файлах архива `test_b3.tar.gz` по 50 разных ID в каждом ранге. В 7 218 строках при пересчёте из позиций релевантных документов обе метрики совпали с точностью 1e−12. После возврата к фиксированной карте оба файла выдачи совпали побайтово.

## Разности на исходном индексе

В таблице результат перебора минус контроль. Интервалы 95% получены по 10 000 парных выборок после усреднения внутри каждого запроса по seed 808, 809 и 810. На PG повторно выбирались 24 семейства (154 запроса), на FiQA 648 вопросов. Показатели по seed, разброс, число выигрышей и регрессий приведены в [switch_test.json](switch_test.json).

| Корпус | Контроль | Δ nDCG@10 [95%] | Δ Recall@50 [95%] |
|---|---|---:|---:|
| FiQA | Фиксированная карта | +0,00868 [+0,00306, +0,01449] | +0,00967 [+0,00218, +0,01777] |
| FiQA | Перестановка | −0,00037 [−0,00233, +0,00160] | +0,00040 [−0,00234, +0,00299] |
| FiQA | BGE | +0,00373 [−0,00137, +0,00876] | +0,00210 [−0,00357, +0,00788] |
| PostgreSQL | Фиксированная карта | +0,00715 [−0,00435, +0,01712] | 0 [−0,02000, +0,02431] |
| PostgreSQL | Перестановка | +0,00417 [−0,00257, +0,01091] | +0,00253 [−0,00347, +0,01628] |
| PostgreSQL | BGE | −0,00376 [−0,01427, +0,00782] | −0,00108 [−0,01596, +0,01329] |

Дополнительная гипотеза по FiQA получила подтверждение относительно фиксированной карты. Перестановка сохраняет набор изменённых позиций и частоты выбора рангов альтернатив. Данные не позволяют приписать улучшение индивидуальному назначению адресов внутри выбранных позиций. Выигрыш над BGE не доказан.

## Наибольшие изменения nDCG@10 к фиксированной карте

| ID | Релевантные страницы или ID | BGE | Фиксированная | 808 | 809 | 810 |
|---|---|---|---|---|---|---|
| pg-test-q081-en | app-pgrestore.html, backup-dump.html | 1 и 3 | 3 и 8 | 1 и 3 | 1 и 3 | 1 и 3 |
| pg-test-q029-ru | functions-json.html | 1 | 1 | 3 | 3 | 1 |
| FiQA 5150 | 229937 | 3 | 3 | 1 | 1 | 1 |
| FiQA 810 | 30596 | 3 | 1 | 2 | 3 | 2 |

## Повтор сводки

Из корня объединённого репозитория в пустой рабочий каталог распаковать архивы `mosaic8/results/{bank0,bank1,discrete,discrete23,switch,bdomain,test_b3}.tar.gz`, сохраняя пути. Выполнить `python -m mosaic8.bank.check_switch <каталог>/ab/b --shuffle --split test`. Скрипт проверяет соответствие адресов исходным JSON, загружает файлы рангов и выполняет парный пересчёт из сохранённых оценок. Для независимой проверки по разметке служит отдельный аудит в `mosaic8/audit`.

### Отдельный запуск RTX

В `test_integration/verified.json` после завершения повторного запуска UZ99 все 18 контрольных сумм B3 совпадают с вычисленными из исходных рангов `test_b3.tar.gz`. U99 стартовал до вычисления повторных рангов из-за сортировки имён задач. Обе проверки зарегистрированы в журнале, подробности в `mosaic8/results/failures.md`. Сверка из корня объединённого дерева без загрузки модели выполняется следующим кодом.

```python
from pathlib import Path
import hashlib, json, tarfile

root = Path("mosaic8/results")
verified = json.loads((root/"test_integration/verified.json").read_bytes())
expected = {k:v for k,v in verified.items() if k.startswith("ab/b/switch/test/")}
with tarfile.open(root/"test_b3.tar.gz") as archive:
    ranks = {p:archive.extractfile(p).read() for p in archive.getnames()
             if p.endswith(".jsonl")}
assert len(ranks) == 18 and set(expected) == set(ranks)
assert all(hashlib.sha256(body).hexdigest() == expected[p] for p,body in ranks.items())
assert sum(len(body.splitlines()) for body in ranks.values()) == 7218
for domain in ("pg", "fiqa"):
    assert ranks[f"ab/b/switch/test/fixed.{domain}.jsonl"] == ranks[f"ab/b/switch/test/return.{domain}.jsonl"]
print("18/18 SHA256, 7218 rows, 2/2 restores")
```
