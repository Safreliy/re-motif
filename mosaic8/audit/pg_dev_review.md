# Независимая проверка черновика PostgreSQL dev

До просмотра выдачи проверены обе формулировки каждой пары в открытом черновике SHA256 `9e9a548636ed78c863978704fd427a785aa983ec28dfedc4410e5478c963724a`. Это проверка предложенных пар агентом, не слепая разметка людьми. Источник — HTML из архива PostgreSQL 17.12 с SHA256 `fa884e085a43ed044fcddbe4cc0ac24018f4b8680353d34c501ae84e76e88a49`. Указаны страницы без суффикса .html и признаки, по которым можно проверить ответ. Контрасты могут частично отвечать на вопросы.

| № | Страница | Основание |
|---|---|---|
|1|logicaldecoding-example|SQL с получением изменений и pg_drop_replication_slot|
|2|logicaldecoding-output-plugin|Список Output Plugin Callbacks|
|3|lo-interfaces|lo_lseek и lo_read|
|4|lo-funcs|lo_from_bytea|
|5|event-trigger-matrix|Таблица 38.1|
|6|event-trigger-table-rewrite-example|no_rewrite ограничивает часы переписывания|
|7|functions-xml|XMLTABLE с XPath|
|8|datatype-xml|Encoding Handling при обмене|
|9|parallel-safety|Различие restricted и unsafe|
|10|parallel-plans|Finalize Aggregate у лидера|
|11|jit-decision|Суммарная оценка стоимости. jit-configuration перечисляет пороги, отвечает частично|
|12|jit-extensibility|Pluggable JIT Providers|
|13|wal-async-commit|Окно риска после подтверждения|
|14|wal-reliability|Сохранение кэша питания от батарей контроллера|
|15|file-fdw|Доступ к серверным файлам только на чтение|
|16|postgres-fdw|Нужна правка. Remote Execution Options объясняет WHERE с функциями и операторами. Правила сортировки отсутствуют. Убрать сортировку в обоих языках|
|17|collation|Пример case_insensitive с deterministic = false|
|18|locale|LC_MESSAGES и LC_MONETARY|
|19|config-setting|Правила include_dir|
|20|runtime-config-file-locations|Параметр config_file|
|21|protocol-error-fields|Коды H и P|
|22|protocol-message-formats|Описание DataRow|
|23|spi-spi-execute|Аргумент read_only|
|24|spi-spi-prepare|Параметры $1, $2|
|25|extend-extensions|Имена скриптов перехода со старой версии на новую|
|26|extend-pgxs|Минимальный makefile для PGXS|
|27|functions-array|array_positions и IS NOT DISTINCT FROM. arrays показывает поиск позиций без ключевого условия о NULL|
|28|arrays|Явные границы в литерале массива|
|29|errcodes-appendix|Таблица кодов SQLSTATE|
|30|error-message-reporting|ereport с errdetail и errhint|
|31|tsm-system-rows|SYSTEM_ROWS|
|32|tsm-system-time|Верхняя граница времени в миллисекундах|

Итог до исправления — 31 пара без замечаний к основной странице, 1 частичная. Предложено синхронно уточнить обе версии №16. Такая проверка не доказывает полноту списка релевантных страниц.
