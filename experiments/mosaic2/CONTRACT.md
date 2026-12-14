# Neural Mosaic II · контракт данных

* codex-3 — tasks.py, protocol, splits, freeze, stats, audit. Вызов tasks.data(split,W,0,n,family) для split source/val/test, n 256/32/32, family local/remote. Результат x,y,xq,yq float32 [P,N,W]. program_ids(split,family) задаёт порядок. split_hash(split,W,family) идентифицирует набор.
* codex-1 — graph.py, motif.py, тесты графа. Mosaic(geometry,W,L,k,P,mode,seed,bank=None,gain=1.5,address='tile',layout_seed=0,map_seed=None). mode source/joint/transfer/random/independent. map_seed — список из P целых. model(x,tau=1.,selection='ste') с режимами ste/soft/hard. model.cost() выдаёт map_bits, map_breakdown, bank_bits, params, mac. model.graph.trace(x,decoded) возвращает активации после tanh. model.export(task=i) возвращает graph,bank,indices,weights,config.
* codex-2 — run*, train*, bench*, raw, checkpoints. Adam на model.parameters(), lr 0.1 для logits/routes, 0.02 для прочих. Сборка одной строкой на программу, один банк и метод в docs/mosaic2/raw/<run_id>/metrics.jsonl. Воспроизведение старой базы отдельно в raw/base с прежними полями. В репозитории сохранены её метрики и манифест, файлы прогнозов и весов старой серии можно восстановить вызовом python -m experiments.mosaic2.run_base из корня в чистую директорию base.
* codex-4 — report*, export*, verify*, models, figures, HTML. Образцы оператора в checkpoints ссылаются на метрики через meta, содержат model.export(task=i) и три строки x,y,pred из запроса.

Условный пример строки, численные значения иллюстративны. Пути относительно docs/mosaic2/. Поля seconds,peak_bytes относятся ко всей группе из batch_tasks задач на одной GPU. diagnostic и checkpoint указывают на общий JSON группы, task — индекс в нём. model — JSON-пример с графом либо null. map_bits — итог за задачу, map_breakdown — расшифровка. scale — множитель исходного масштаба. Ключ метода method принимает transfer/random/rms/shuffle/joint/independent/mlp/matched. phase val/test указывает разбиение. Для общей статистики обязательны также geometry, address, k, W, L, layout_seed и scale.

```json
{"run_id":"pilot","phase":"val","split_hash":"<sha256>","family":"local","program_id":"local-val-00","W":16,"L":4,"geometry":"B","address":"tile","k":16,"layout_seed":0,"bank_seed":0,"map_seed":9383,"method":"transfer","scale":1.0,"shots":32,"queries":512,"updates":200,"map_bits":240,"map_breakdown":{"indices":240},"bank_bits":2048,"params":64,"mac":240,"nmse":0.4,"soft_nmse":0.3,"train_nmse":0.37,"seconds":0.5,"peak_bytes":10000000,"batch_tasks":16,"task":0,"diagnostic":"checkpoints/pilot/0000.json","checkpoint":"checkpoints/pilot/0000.json","model":"checkpoints/pilot/0000_0.json"}
```

## Команды оператора

Проверка опубликованных файлов из корня проекта требует Python 3.10+ без CUDA.

```sh
python -m experiments.mosaic2.bench_check
```

Для повтора нужны NumPy и PyTorch CUDA. На RTX 5070 Ti использованы драйвер 610.62, Python 3.12.7, NumPy 2.2.6, PyTorch 2.11.0+cu128 без изменений существующей среды, FP32, TF32 для matmul выключен, один поток CPU. На Windows это %USERPROFILE%\remotif-time-bec9ea79\.venv\Scripts\python.exe. Рабочая директория прогона — отдельная %USERPROFILE%\mosaic2_8dcf953f. Код и параметры зафиксированы в manifest.json, время в нём — Unix. При проверке хешей нужны исходные окончания строк LF. Отдельные CUDA-операции накопления могут расходиться из-за порядка сложения. Побитовая воспроизводимость при смене устройства или среды не гарантируется.

Команды ниже для Bash в корне репозитория, с записью в **новое** дерево. В опубликованных логах root был docs/mosaic2. Запуски отказываются перезаписывать существующую директорию серии. После каждого шага проверить DONE, для новых серий ещё и complete.json. Манифест записывается при старте. Файлы метрик и модели публикуются заменой временного файла, во время обучения могут присутствовать ещё не включённые в сводный журнал чекпоинты. PID Python сохранён в манифесте и логе. Каталог raw/base хранит только журналы репликации. Из первоначальной структуры вывода старого тренера имена файлов прогнозов и весов в этих строках оставлены как ключи для повторной генерации.

```sh
set -e
dest=repeat
mkdir "$dest"
cp docs/mosaic2/freeze.json "$dest/"
python -m experiments.mosaic2.run_base
python -m experiments.mosaic2.run axialA axis --stop 1 --root "$dest"
python -m experiments.mosaic2.run axialB axis --start 1 --root "$dest"
python -m experiments.mosaic2.run combo combo --configs '[["dilate","row",16],["dilate","edge",16]]' --root "$dest"
python -m experiments.mosaic2.run tune tune --configs '[["dilate","row",16],["dilate","edge",16],["B","tile",16]]' --root "$dest"
python -m experiments.mosaic2.run_final confirm defd32d55ff125605bbac7cccd7409131bd9ab7e --root "$dest"
python -m experiments.mosaic2.bench bench --root "$dest"
```

Для репликации старого опыта run_base создаёт base/ рядом с repeat/. При первоначальном запуске нового опыта test открывался только после фиксации выбора коммитом defd32d. Сверить SHA-256 поля freeze_sha256 с файлом freeze.json и исходным коммитом. Воспроизведение привязано к уже зафиксированному выбору. Порядок для контрольной суммы axialB в freeze.json — конкатенация raw/axialB/metrics.jsonl (608 строк) и raw/axialA/metrics.jsonl (32 строки). Первый B16 фактически считался отдельным процессом. В tune для transfer ×1 использовался ранее полученный результат. Вариант tile K65536 пропущен из-за размера словаря и логитов. Две общие точки для единого индекса — 240 и 480 бит. При 960 битах сравнивались row и edge.

На Windows основной процесс запускался отдельно через run_windows.ps1 с параметрами -Python (полный путь), -Run confirm и -Commit (полный хеш). Рабочий каталог в этом случае содержит experiments/ и docs/mosaic2/freeze.json. Проверять оба PID, оболочка записана в confirm.pid (7760), Python в confirm.log (18980). Скрипт предназначен для новой пустой серии. Команды коротких серий шли последовательно через SSH, stdout перенаправлялся в <run_id>.log и сохранён в raw/. Логи CUDA не включают посторонние процессы.

## Поля, проверка и ограничения

* В source.jsonl 600 обновлений, 256 примеров, 32 программы вместе. На val и test 200 обновлений, 32 примера, 16 и 32 программы соответственно. На каждом шаге полный набор, среднее NMSE по программам, tau линейно от 1 до 0,25. Валидационные и финальные модели оцениваются с жёстким argmax, для диагностики также с мягкой смесью при 0,25. Нулевые смещения. Seed карты — первые 8 шестнадцатеричных цифр SHA-256 от строки m2/{bank_seed}/{program_id}/{W}/{L}. Для bridge и perm seed раскладки равен 1000 + bank_seed.
* Контроль rms меняет длину каждого вектора коэффициентов случайного типа до длины обученного. Он использует информацию о результате предобучения. Один и тот же тип доступен на всех слоях, у него нет отдельных послойных параметров. shuffle переставляет каждый коэффициент независимо между типами при сохранении его распределения. Совместный joint имеет по банку на задачу. Для matched повторён transfer с новым банком при базовом масштабе ×1. Он сопоставим с абляциями ×1. При independent и mlp цены словаря и карты равны нулю, полная модель требует 32 × params бит на задачу без заголовка. MLP имеет скрытую ширину 16, две tanh. У неё L обозначает сравниваемую серию. Для контроля L=8 вычисление MLP остаётся тем же.
* Checkpoint содержит конечные индексы, начальную жёсткую карту, веса и диагностику. Обучение с промежуточного шага не возобновляется. В trace.grad для каждого тензора указаны норма и дисперсия градиента. layers содержит по задачам дисперсию после tanh, долю |активация| > 0,95 и дисперсию градиента суммы NMSE по активациям на поддержке с фиксированной жёсткой картой. seconds — время цикла обучения после инициализации и до оценки, включая трассировку. peak_bytes — максимум torch.cuda.memory_allocated за этот цикл, включая резидентные данные и модель. Не суммировать повторённые значения по программам одной группы.
* raw/bench/bench.jsonl проверяет реальную сеть seed 10 local-test-00. У каждого замера 30 прогревов и 11 серий по 50 последовательных вызовов PyTorch eager с синхронизацией между сериями, время на CPU. median_us — медиана средних микросекунд на целый вызов (1 либо 512 строк). Данные уже на GPU. Порядок замеров перемешан с seed 12001. Для decode индексы уже развёрнуты в int64 на GPU, подбор весов и сборка матриц выполняются на каждом вызове. У независимых весов только сборка. Для dense нормировка включена в заранее подготовленные матрицы. MLP измеряется непосредственно. Время распаковки файла и пересылка не учитываются. mac — число вкладов рёбер, dense_mac — объём фактического матричного умножения на пример без tanh, декодирования и подготовки. peak_bytes включает резидентные тензоры и вход, extra_bytes — прирост при выполнении. Точность таймингов зависит от загрузки Windows и GPU. Это характеристика конкретного исполнителя.
