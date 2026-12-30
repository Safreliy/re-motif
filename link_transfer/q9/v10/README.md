# Q9 V10 · код измерения и обучения

Здесь девять модулей финального сравнения. [Исходные SHA-256](sources.json) взяты из регистрации Q9. Семь модулей сохранены побайтно. В `score.py` и `score9.py` убрана привязка аргумента `--model` к пути на одной машине. [Хеши этой версии](portable.json) учитывают правку. Размер, SHA-256, схема тензоров, конфигурация и токены проверяются как прежде.

| Задача | Где смотреть |
|---|---|
| Загрузка Qwen3, скалярная квантизация, повышение точности строк | [q8.py](q8.py) |
| Сумма векторов, выделение групп, обучение, упаковка и чтение | [mechanism9.py](mechanism9.py), [mechanism.py](mechanism.py) |
| Сильный скалярный контроль и нормировка оставшихся строк | [scalar9.py](scalar9.py) |
| Статьи, разбиение и выбор весов | [feedback.py](feedback.py), [q8_policy.py](q8_policy.py) |
| Калибровка, оптимизатор, таймер, выбор состояния, загрузка и NLL | [score9.py](score9.py), [score.py](score.py) |

## Проверить код на CPU

Из этого каталога с Python 3.10+, NumPy и PyTorch. Тест использует синтетические тензоры. Вариант `--quick` проверяет маленькие примеры, формат, градиенты и шаг оптимизатора. Полная команда включает проекции 3 072 × 1 024, полное покрытие и распределение строк.

```sh
python -B check_codec.py --quick
python -B check_codec.py --allocator
```

## Запустить новое сравнение на CUDA

Нужны PyTorch с CUDA, NumPy, pyarrow и tokenizers. Подготовьте каталог `raw` с файлами следующих версий. Данные и веса не включены в репозиторий.

- [Qwen/Qwen3-0.6B, c1899de](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) — `config.json`, `tokenizer.json`, `model.safetensors`.
- [WikiText-2 raw, b08601e](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) — `train-00000-of-00001.parquet` и `validation-00000-of-00001.parquet`.

`prepare_inputs.py` сохраняет разбиение по статьям и проверяет хеши открытых данных. Запускайте из этого каталога. Каждому варианту нужен новый каталог вывода. В примере новый seed, обучение по CE и внутренний отбор по fit. Выполняйте команды по очереди на одной свободной видеокарте.

```sh
python -B prepare_inputs.py raw inputs
python -B cache_bootstrap.py score9.py --root inputs --model raw/model.safetensors --out private-run --seed 210101 --arms private --steps 8192 --checkpoints 0,48,96,192,384,768,1152,1536,2304,3072,4608,6144 --lr .002 --scale-lr .002 --layers 0,2,4,6,8,10,12,16,20,24,26,27 --schedule cosine --seconds 300 --event-clock elapsed --inner-full --student-only --bench 3 --rows 768 --codec vq_mid --cap 196608 --placement fixed --rest-norm --fit-only
python -B cache_bootstrap.py score9.py --root inputs --model raw/model.safetensors --out norm-run --seed 210101 --arms norm --steps 8192 --checkpoints 0,48,96,192,384,768,1152,1536,2304,3072,4608,6144 --lr .002 --scale-lr .002 --layers 0,2,4,6,8,10,12,16,20,24,26,27 --schedule cosine --seconds 300 --event-clock elapsed --inner-full --student-only --bench 3 --fit-only
```

В каждом каталоге появятся `registration.json`, журнал JSONL и итоговая квитанция варианта. Исполнение ограничено по времени. Число обновлений зависит от устройства. Запуск с `--fit-only` не читает закрытый тест и не воспроизводит процедуру допуска в финал. Результаты зарегистрированного сравнения пересчитываются [по сохранённым суммам потерь](../evidence/README.md).
