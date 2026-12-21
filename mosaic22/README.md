# Neural Mosaic XXII

[Промежуточный открытый срез и ограничения, 21 декабря 2026 года](SNAPSHOT.md). Эксперимент продолжается.

Основная гипотеза и допуски закреплены в [protocol.json](protocol.json). Исходный J30 dd5 joint16 shared seed 2001 и DP6 protect+dd5 собираются из уже доступных артефактов. Авторизованные запуски на GPU принадлежат оператору №1. Для каждого пакета очередь сверяет привязку протокола, решение, источник входов и хеш профиля.

## Локальная воспроизводимость

Из корня репозитория выполняются тесты алгоритма greedy-верификации и генерация автономного отчёта. Отчёт принимает квитанции очереди и выводит только найденные данные.

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v mosaic22.draft.test_verify
PYTHONDONTWRITEBYTECODE=1 python mosaic22/report.py \
  --results mosaic22/results --out mosaic22/REPORT-MOSAIC-22.html
```

[REPORT-MOSAIC-22.html](REPORT-MOSAIC-22.html) открывается локально. Для пересчёта подтверждающей статистики передайте `--confirm-binding <M.json>`, где зафиксированы одобренный статус M, `protocol_sha256` и `ordered_speed_sources`. Подтверждающие строки содержат контекст, источник, слот, сторону, оба SHA токенов, время TTFT и decode, число декодированных токенов и признак `confirm`. Протокол определяет ABBA для нечётных и BAAB для чётных источников. EOS-проверки прикрепляются отдельными строками с `confirm_eos`. Выход отчёта при неполном наборе имеет статус «данных мало».

## S. Открытая CUDA-регрессия

Перенесите в `E:/MosaicXXII/inputs/open-smoke` файлы `open-binding.json`, `dp6-signatures.json`, `r34_dp6dd5.dev.jsonl`, `r38_dd5shared2001.dev.jsonl` из открытого архива XXI, сверив `RUN01-SHA256SUMS`. Код worker остаётся в `code/mosaic22/model`, текущий каталог и кэши находятся внутри XXII. Оператор передаёт очереди следующую форму команды.

```powershell
$python = 'D:/MosaicXI/env/Scripts/python.exe'
$root = 'E:/MosaicXXII'
& $python -IB "$root/code/mosaic22/model/worker.py" --root $root `
  --inputs "$root/inputs/open-smoke" --binding "$root/plans/host.json" `
  --binding-sha256 $hostSha --arm shared2001
```

Второй пакет задаёт `--arm dp6`. После загрузки worker отдаёт `ready.cases` с точным порядком ID и SHA входов. Квитанции содержат 18 сверок NLL и 12 сверок логитов на модель. Старые CLI служат только справочными материалами.

## C/D. Прототип с блочной верификацией

Привязка обучения и открытых источников хранится в [draft/dev.json](draft/dev.json). Граф использует embeddings, строки LM head и реальные G/U/D J30 из слоёв 0 и 24. Обучение использует top-32 KL и нормированную ошибку скрытого состояния. Связи с тензорами проверяются через адреса CUDA storage. Контроли включают обученный граф без банка, физическую копию для сравнения памяти и suffix draft. При откате восстанавливается весь hybrid cache, включая историю PLE, свёртки, recurrent и compressed KV.

После S и проверки №3 оператор размещает проверенный код в `code/mosaic22`, открытые токены P01–P06 в `inputs/pilot`, заранее создаёт `checkpoints`. Генератор создаёт два файла на пакет. В командах ниже `binding.json` и `proof.json` обозначают заранее зафиксированный профиль и квитанцию допуска. `startup-s` заменяется пределом загрузки, полученным в S.

```sh
python -B mosaic22/draft/make_plan.py \
  --out scratch/d-plans --protocol mosaic22/protocol.json \
  --profile scratch/binding.json --proof scratch/proof.json \
  --dev mosaic22/draft/dev.json --pilot-lock inbox/codex-3/pilot/pilot.json \
  --stage train --startup-s 900 --series-s 1800 --planned-tasks 1
```

Далее генератор принимает `--stage short --arm forced_reject --context 256 --k 2` для проверки отката. После отдельного обучения **shared** используется `--stage short --arm shared --checkpoint-sha256 <SHA>`. Параметр берётся из поля `trained.shared.checkpoint_sha256` квитанции обучения. Для допуска полномерных пар добавляются `--stage pilot --prior-terminal <terminal.json>`. Указанный predecessor обязан иметь тот же профиль и завершиться успешно. В обоих случаях устанавливается полный планируемый объём через `--planned-tasks`. При использовании фазового допуска его версия входит в профиль. Прогрев и inference таймер записываются отдельно.

Сырые данные корпуса и веса connector находятся вне git. Случаи реального EOS используют `real_eos: true`, `steps: 63` для предела 64 токена и `steps: 127` для задач SQL с пределом 128. Фиксированный профиль из 128 шагов decode записывает 129 токенов с первым токеном из TTFT.

## E. Независимый кодек и подстановка в DP6

[external/pilot.json](external/pilot.json) связывает официальный wheel, тренировочные входы и независимые P04–P06. Wheel `gguf-0.19.0-py3-none-any.whl` должен иметь SHA256 `70bcd10edfe697fb2dad6e40af2234b9d8ece9a41a99761405121ebda1c3c1cd`. Источник wheel и справка по формату приведены в конце абзаца. [Релиз gguf 0.19.0](https://pypi.org/project/gguf/0.19.0/) · [Описание типов GGML](https://github.com/ggml-org/llama.cpp/wiki/Tensor-Encoding-Schemes)

Операторская команда для одного ограниченного открытого случая использует полный путь к каждому из файлов и заранее вычисленные SHA. Значение `input_sha256` для `E/local01` совпадает с SHA файла `external/pilot.json`.

```powershell
& $python -IB "$root/code/mosaic22/external/worker.py" --root $root `
  --inputs "$root/inputs/open-smoke" --binding "$root/plans/host.json" `
  --binding-sha256 $hostSha --wheel "$root/deps/gguf-0.19.0-py3-none-any.whl" `
  --pilot "$root/plans/e-pilot.json" --pilot-sha256 $eSha `
  --pilot-dir "$root/inputs/pilot" --dev "$root/plans/dev.json" `
  --dev-sha256 $devSha --case-id E/local01
```

При одной внешней Q4_0 основе измеряются чистая квантизация, новый общий и частный ремонты. Выбор экспертов определяется частотой маршрутов в train, а не результатами оценки. Причинный контроль по бюджету добавляет Q5_0 в часть блоков вместо поправки. Равенство байтов учитывает коды, scales, параметры, коэффициенты и таблицы связей. Общие дескрипторы тензоров и детерминированная раскладка не меняют сравниваемую разницу. Пара с контролируемым удалением эксперта позволяет отдельно видеть цену pruning. Фактическое покрытие маршрутов входит в квитанцию по каждому входу.

Сквозное измерение возвращает NLL на одних и тех же токенах. Полная опубликованная GGUF и нативный llama.cpp имеют отдельный системный критерий допуска. Сравнение Torch после распаковки ограничено качеством весовой интервенции.

## B. Микрошаг маршрутизации

[model/fast_route.py](model/fast_route.py) использует одну передачу восьми ID на CPU, индексирует только активные упакованные группы и суммирует экспертов по прежнему порядку. Многотокенный вызов использует существующую реализацию. Функция `microbench` возвращает синхронизированные интервалы ABBA и точное сравнение тензоров. Полный парный worker принимает `arm: fast_route` с тем же SHA префикса, что у J30.

## Дополнительные открытые проверки

[C · MTP и oracle](c_spec/README.md) содержит воспроизводимый аудит заголовков FP8, отдельный план идеальной верификации и малый авторегрессионный draft. [Кандидат D-02](c_spec/d02-protocol.json) использует штатный журнал состояния и `crop` установленного Transformers. Проба `native_boundary` проверяет нулевое принятие и откат после одного принятого токена, сравнивает поля кэша и следующие greedy ID с чистым прогоном. Результат исходного D и основной критерий остаются привязаны к исходному профилю.

[Протокол B-FUSED-01](c_spec/b_fused_protocol.json) связывает проверенное NVRTC-ядро, формы GU и down и парную проверку целой модели. Для диагностического нового пакета генератор принимает независимо привязанный P02 и уже проверенный файл NVRTC рядом с CUDA-исходником.

```sh
python -B -m mosaic22.c_spec.probe_plan \
  --out scratch/b-plans --profile scratch/binding.json --proof scratch/proof.json \
  --protocol mosaic22/protocol.json --dev mosaic22/draft/dev.json \
  --prefix inbox/codex-3/pilot/P02.json --arm fused \
  --nvrtc inbox/codex-1/nvrtc_qmv.py --startup-s 120 --series-s 600
```

Укажите `--arm fused_fast` для совместного профиля и `--arm fast_route` без NVRTC для самостоятельной маршрутизации. Реальные малые draft запускаются с `--arm suffix` и `--arm tiny` на P02 после отдельного допуска. Для D-02 передаётся P01 и `--arm native_boundary`, затем проверенный SHA существующего D checkpoint для `--arm native_shared`. Лимиты запуска связываются с актуальной квитанцией оператора. Заложенный стоп при несовпадении токенов действует до рассмотрения ускорения.

[E-02](external/e02-protocol.json) проверяет полный слой маршрутизируемых экспертов с оригинальным кодеком. [e02-open.json](external/e02-open.json) связывает открытые шесть семей train и три pilot. Полноразмерное вмешательство запускается по одному слою после ограниченного tile. Полные байты включают метаданные и выравнивание. На один исправленный слой приходится 453 764 480 байт в обоих вариантах равного бюджета, в том числе 751 616 байт параметров и карт ремонта либо 187 904 блока с повышением Q4_0→Q5_0. Размеры фактически использованных буферов и SHA измеряются отдельно.

```sh
python -B mosaic22/external/e02_plan.py \
  --out scratch/e02-plans --profile scratch/binding.json --proof scratch/proof.json \
  --protocol mosaic22/protocol.json --open-lock mosaic22/external/e02-open.json \
  --layer 0 --stage tile --startup-s 120 --series-s 600 --planned-tasks 1
```

Результат tile оценивает чтение, кодирование и исполнение затронутых маршрутов. После измерения выбираются фиксированные лимиты для отдельных `short` и `pilot`. Пилот требует точный predecessor и заново сверяет отпечатки train/validation и обоих ремонтов. Код открытого worker не читает закрытые S/Q и новый E holdout.

## Q-open. Два исходных профиля на девяти открытых задачах

[Протокол Q-open](q_open/protocol.json) связывает девять готовых последовательностей ID от аудитора по трём доменам. Профили J30 и DP6 имеют одинаковый stop policy, пределы 128/64/64 и одну обработку завершающего EOS. Квитанция сохраняет TTFT, декодирование, долю завершений, число токенов и SHA вывода. Ответы для оценщика остаются в scratch. Поле совпадения ID между моделями в критерий качества не входит.

Решение #5798 закрепляет worker из `d8131da` с SHA256 `4494d605ff4bad64060578625956488656f07baf202f36d0adc64c6c4a180290`. В таблицу качества входят квитанции `case_mode=pilot`. Даже реальный EOS в короткой пробе учитывается только для допуска.

```sh
python -B -m mosaic22.q_open.plan \
  --out scratch/q-plans --profile scratch/binding.json --proof scratch/proof.json \
  --protocol mosaic22/protocol.json --quality-lock mosaic22/q_open/protocol.json \
  --requests inbox/codex-3/qpilot/requests.jsonl --domain sql --model-arm shared2001 \
  --stage short --startup-s 120 --series-s 600
```

Оператор ставит по одному short на профиль `model_arm × domain`, затем по три полной длины при `--stage pilot --prior-terminal <terminal.json>`. В отдельном `--stage nll` параметр `--answer-tokens` передаётся только после генерации. Независимый файл связывает вход, канонические токены ответа и общую последовательность по SHA256. Число целевых токенов и сумма NLL сохраняются отдельно. Для SQL каноническая последовательность описывает один из допустимых запросов, оценщик генерации использует результат выполнения в read-only SQLite.

## Диагностика P01 idx8

[Протокол P01-IDX8-DRIFT-01](c_spec/drift-protocol.json) привязан к двум фактическим квитанциям отказа. Вариант fast_route проверяется на одном последнем шаге и по всей истории принудительно поданных токенов. Штатный verifier проверяется с двух- и трёхтокенными блоками и с повтором настоящего suffix. В результате отдельно записываются первые различия hidden и маршрутов, два верхних логита и разрыв, активные группы QSA, маскированный пул и хвост. Эта диагностика не возобновляет остановленные профили B или C.

## A-FP8. Один слой teacher-forced с общей загрузкой

[A-FP8-L0-01](a_fp8/protocol.json) использует только исходный L0 заданной FP8-ревизии, оригинальные строки embedding и четыре заранее связанные открытые последовательности по 64 токена. Веса читаются из существующего каталога. Эксперты переносятся плитками по восемь и раскрываются в BF16 с исходными scales. Измеряются материализация на CPU, передача H2D, раскрытие и размещение весов, прогрев и четыре блока ABBA. B1 выполняет четыре независимых форварда, B4 обрабатывает те же позиции группой. Оба используют один экземпляр весов. Сравнение полного скрытого тензора проверяет конечность, относительную ошибку и точную повторяемость B1. Время физического чтения с диска отдельно не измеряется.

```sh
python -B -m mosaic22.a_fp8.plan \
  --out scratch/a-fp8-plans --profile scratch/binding.json --proof scratch/proof.json \
  --protocol mosaic22/protocol.json --probe-lock mosaic22/a_fp8/protocol.json \
  --source-dir inbox/codex-3/pilot
```

Оператор сверяет свободную память и запечатывает один случай с ограничением в 180 секунд. Квитанция относится к одному слою без головы, полного прохода сети и генерации. Результат с численным расхождением остаётся диагностикой.

## D-02. Изоляция эффекта обрезки кэша

[Протокол D02-CROP-ISOLATION-01](c_spec/crop_isolation_protocol.json) задаёт один открытый случай P01 с двумя границами принятия и двумя отвергаемыми суффиксами. Перед crop снимается состояние принятого префикса той же блочной траектории. Дальше сравниваются байты полей, отдельный последовательный B1 и следующие три фиксированных входа. Для QSA отдельно записываются готовые видимые группы, временный замаскированный пул и сырой хвост. GPU-пакет требует отдельный seal и не оценивает скорость.

```sh
python -B -m unittest -v mosaic22.c_spec.test_crop_isolation
python -B -m mosaic22.c_spec.crop_isolation_plan \
  --out scratch/d02-crop-plan --profile scratch/binding.json --proof scratch/proof.json \
  --protocol mosaic22/protocol.json --diagnostic mosaic22/c_spec/crop_isolation_protocol.json \
  --p01 inbox/codex-3/pilot/P01.json
```

## E-02. Расчёт допуска к M до раскрытия

[Правила решения E-02-M-DECISION-01](external/e02-admission.json) связывают квоты и исходный протокол. Планировщик принимает только открытые манифесты и квитанции всех трёх слоёв. Объём равен наибольшему доступному префиксу из 9, 12, 15 или 18 семей с равным числом семей для каждого из трёх доменов. Каждый слой требует бюджет одного старта, все позиции и запас на окончательный watchdog. В общей оценке предусмотрены технический резерв загрузки и один полный случай. Показатель MDE использует два сценария дисперсии. Внутридоменную дисперсию по одному пилотному источнику в домене оценить нельзя. Полученный размер требует отдельного решения M и независимой проверки.

```sh
python -B -m mosaic22.external.e02_admission \
  --admission mosaic22/external/e02-admission.json \
  --protocol mosaic22/external/e02-protocol.json --open-lock mosaic22/external/e02-open.json \
  --pilot scratch/e02/L0/pilot/terminal.json scratch/e02/L0/plans/manifest-pilot.json \
  --pilot scratch/e02/L20/pilot/terminal.json scratch/e02/L20/plans/manifest-pilot.json \
  --pilot scratch/e02/L39/pilot/terminal.json scratch/e02/L39/plans/manifest-pilot.json \
  --remaining-gpu-s "$e02_remaining_gpu_seconds" --as-of-utc "$e02_decision_utc"
```

## M-Q. Расчёт парного объёма по завершённому открытому пилоту

[Подпротокол M-Q](q_open/main-admission.json) фиксирует пары, порядок загрузок, критерий и правило выбора одинакового числа семей на домен. Планировщик сверяет операторские числовые квитанции и независимую оценку по SHA до расчёта времени. Для каждого профиля берётся максимум контроллерного и модельного времени с запасом 25%. Полный токенный лимит выводится как отдельный сценарий нагрузки. Мощность зависит от предположений о парных расхождениях и не используется для замены семей или выбора объёма.

    python -B -m unittest -v mosaic22.q_open.test_main_admission
    python -B -m mosaic22.q_open.main_admission \
      --admission mosaic22/q_open/main-admission.json --base-protocol mosaic22/protocol.json \
      --open-protocol mosaic22/q_open/protocol.json --quality-lock mosaic22/eval/quality.lock.json \
      --timing-summary scratch/q-pilot/summary.json --timing-summary-sha256 "$q_open_timing_sha" \
      --scored-summary mosaic22/audit/Q-open-scored.json --scored-summary-sha256 "$q_open_scored_sha" \
      --open-mirror scratch/q-pilot/metadata --remaining-gpu-s "$q_remaining_gpu_seconds" \
      --nll-reserve-s "$q_separate_nll_seconds" --as-of-utc "$q_decision_utc"

В метаданных зеркала для каждого профиля нужны три JSON-квитанции owner, worker и terminal. После сохранения обеих ветвей аудитор получает эталоны для независимой оценки, а оператор получает отдельную привязку канонических ответных токенов для NLL. Эталонные ответы отсутствуют в пакетах генерации.

[Дополнительный лимит NLL](q_open/nll-admission.json) резервирует 8400 секунд на генерацию и 3600 на отдельную оценку NLL. При расчёте генерации передайте обе квоты как 12000 секунд общего времени и 3600 секунд отдельного резерва. Итоговый парный объём должен пройти оба лимита по фактическим открытым пилотам. Для числовой сводки NLL оператор использует шесть проверенных пар terminal и manifest. В публикацию попадают время, численные суммы NLL, число позиций и хеши, без текстов или последовательностей ID.

    python -B -m mosaic22.q_open.nll_admission \
      --admission mosaic22/q_open/nll-admission.json --generation-lock mosaic22/q_open/main-admission.json \
      summarize-open --reference-tokens scratch/q-open-nll.jsonl \
      --profile "$q_nll_terminal_1" "$q_nll_plan_1" --profile "$q_nll_terminal_2" "$q_nll_plan_2" \
      --profile "$q_nll_terminal_3" "$q_nll_plan_3" --profile "$q_nll_terminal_4" "$q_nll_plan_4" \
      --profile "$q_nll_terminal_5" "$q_nll_plan_5" --profile "$q_nll_terminal_6" "$q_nll_plan_6" \
      > scratch/q-open-nll-numeric.json

    python -B -m mosaic22.q_open.nll_admission \
      --admission mosaic22/q_open/nll-admission.json --generation-lock mosaic22/q_open/main-admission.json \
      joint --generation-receipt scratch/q-generation-sizing.json --generation-receipt-sha256 "$q_gen_sha" \
      --open-nll-summary scratch/q-open-nll-numeric.json --open-nll-summary-sha256 "$q_nll_summary_sha"

## Основные планы E-02 и Q после допуска

E-02 использует исходные байты профилей L0/L20/L39, их настоящие открытые квитанции и M proof оператора. Генератор принимает по одной тройке layer, profile и terminal для каждого слоя. После подготовки модель сверяет полный хеш обучения и поправок с исходным пилотом. На каждый запрос читается только уже выданная оператором семья. Скрипт пересчёта получает пути к трём терминальным квитанциям и манифестам. Сквозной равновесный итог требует полных 18 семей во всех слоях.

    python -B -m unittest -v mosaic22.external.test_e02_main
    python -B -m mosaic22.external.e02_main --help

Каждая фаза Q имеет шесть манифестов с одинаковыми семьями по доменам. Фаза генерации получает только канонические токены запросов. Выпуск файлов с целевыми токенами связывается с шестью неизменными терминальными квитанциями генерации. Парный пересчёт принимает независимую числовую оценку и SHA. Содержательная корректность считается на завершившихся парах, а операционная доля успехов по всему первоначальному плану. Для пропусков сохраняются отдельные статусы.

    python -B -m unittest -v mosaic22.q_open.test_main_runner
    python -B -m mosaic22.q_open.main_plan --help
    python -B -m mosaic22.q_open.main_replay --help

## B-02. Независимая точная распаковка

[B-02](b_unpack/protocol.json) меняет одну функцию распаковки в исходном Group.evaluate. До парных измерений проверяются все активные битности, BF16, signed zero, реальные матрицы и отсутствие распаковки для пропущенных экспертов. Планировщик пар принимает только собственную завершённую численную квитанцию B-02. Контексты 256, 2K, 8K и реальный EOS имеют отдельные открытые профили прежнего размера.

    python -B -m unittest -v mosaic22.b_unpack.test_unpack
    python -B -m mosaic22.b_unpack.micro_plan --help
    python -B -m mosaic22.b_unpack.timing_plan --help
