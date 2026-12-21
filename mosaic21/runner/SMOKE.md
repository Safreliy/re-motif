# RUN-01 · Открытая CUDA сверка

Пакет к допуску Conductor. Модели читает только оператор codex-1 после независимой сверки. Все четыре запуска используют старые каталоги только для чтения. Закрытый XX исключён.

На Windows положить перечисленные в `RUN01-SHA256SUMS` файлы из `runner/` коммита 41c8c35 в `E:\MosaicXXI\code\run01`. Рабочий каталог соответствует выделенной директории попытки оператора внутри XXI. Оператор выставляет `TMP`, `TEMP`, `HF_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH` внутри XXI, а `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` и `PYTHONDONTWRITEBYTECODE` в 1. `-IB` включает изоляцию импорта и запрет записи байткода. Утверждённый manifest оператора должен связать код, среду, веса, рецепты и команды до их исполнения.

Пара базовых команд PowerShell. Каждый вызов представляет отдельное задание очереди. В очередь передаются раздельные аргументы без интерпретации как скрипта. Вызовы ниже иллюстрируют точные аргументы Python. Папка `results` создаётся оператором в XXI заранее. Для повтора после технической ошибки использовать новый указанный оператором каталог.

```powershell
$python = 'D:\MosaicXI\env\Scripts\python.exe'
$inputDir = 'E:\MosaicXXI\code\run01'
$runner = "$inputDir\run.py"
$binding = '8ef2bdc1b7c4bc6b0970603eef66de13187ab08e87d626ce3d15b99e42260bd2'
$signatures = 'e04658bdafefecec75e948341e8c754773291d3a66190ce5f27aaee9f16f2163'
& $python -IB $runner smoke --arm shared2001 --inputs $inputDir --binding-sha $binding --signatures-sha $signatures --output E:\MosaicXXI\results\run01-smoke-shared
& $python -IB $runner smoke --arm dp6 --inputs $inputDir --binding-sha $binding --signatures-sha $signatures --output E:\MosaicXXI\results\run01-smoke-dp6
& $python -IB $runner speed --arm shared2001 --inputs $inputDir --binding-sha $binding --signatures-sha $signatures --output E:\MosaicXXI\results\run01-speed-shared
& $python -IB $runner speed --arm dp6 --inputs $inputDir --binding-sha $binding --signatures-sha $signatures --output E:\MosaicXXI\results\run01-speed-dp6
```

Сверка каждой модели фиксирует 18 открытых NLL и 12 открытых B1. В CUDA B1 требуются совпадения ID, порядка, SHA токенов, всех четырёх логитов, argmax и правильности. Допуск NLL суммы 0,00006103515625 нат на документ из 255 целевых токенов. Первое расхождение останавливает затронутую сверку и остаётся в журнале. Референсы B1 читаются по закреплённому SHA из `E:\MosaicXX\summaries`. Референсы NLL входят в пакет и идентичны историческим SHA. Непереставляемой основой является один набор dd5 nonrouted подписей для A и DP6.

Открытый speed smoke прогревает 4 шага и замеряет 8 дальнейших шагов на одном длинном открытом источнике при 256, 2048 и 8192 токенах. Он годится для проверки памяти, путей и порядка величины ETA. Для оценки гипотезы скорости нужен отдельный пакет с несколькими источниками, ABBA и 256 шагами.
