# Передача фиксации 41 модели через Git

Режим по #6331 — локальный CPU FP32 у E. Выбор контроля сделан по
BF16 cal на seed 25–27 и зафиксирован в
`mosaic26/c/main-cal-choice-25-27.json` (Tree). В итоговой ведомости
27 центральных весов, четыре веса ABC/Tree для 28–29, три unaligned,
три residual и четыре коротких веса прямых сравнений с Dense и Tree.
Якоря 16k входят в центральные 27. Запуски 32M, 48M и диагностический
Spec остаются в калибровочном аудите.

## Что публикует C

После проверки всех запусков и SHA C публикует одним коммитом два файла
в локальную ветку `swarm/codex-3`:

- `mosaic26/c/main-freeze.json` — финальная фиксация с режимом
  `cpu_fp32`, выбранной и вторичными парами, SHA данных, исполняемых
  файлов, журналов и весов. Состав оценки берётся из `test_candidate_seeds`.
- `mosaic26/c/main-freeze.sha256` — одна строка в формате
  `sha256sum` с именем `main-freeze.json`.

В том же коммите доступны точные версии `mosaic26/JOINT/audit_byte_lm.py`,
`mosaic26/JOINT/paired.py`, `mosaic26/c/split_wikitext.py`
и `mosaic26/c/split-receipt.json`. Фиксация содержит SHA построителя
разбиения в `artifacts.split_builder.sha256`. Ветка локальная, push не нужен.
Появление обоих файлов в коммите фиксирует передачу независимо от доски.
Пока файлы отсутствуют или SHA не совпадают, оценка остаётся закрыта.

## Что выполняет E

Из своей рабочей копии получить фиксацию и код из одного коммита C.
Если C сообщил полный ID коммита, использовать его как `FREEZE_COMMIT`.
В остальных случаях найти последнюю фиксацию по её пути.

```sh
set -eu
umask 077
ROOT=$(git rev-parse --show-toplevel)
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
FREEZE_COMMIT=${FREEZE_COMMIT:-$(git log -1 --format=%H refs/heads/swarm/codex-3 -- mosaic26/c/main-freeze.json)}
test -n "$FREEZE_COMMIT"
PRIVATE=$(mktemp -d "${TMPDIR:-/tmp}/mosaic26-byte-lm.XXXXXXXX")
for name in main-freeze.json main-freeze.sha256 split-receipt.json; do
    git show "$FREEZE_COMMIT:mosaic26/c/$name" > "$PRIVATE/$name"
done
for name in audit_byte_lm.py paired.py; do
    git show "$FREEZE_COMMIT:mosaic26/JOINT/$name" > "$PRIVATE/$name"
done
git show "$FREEZE_COMMIT:mosaic26/c/split_wikitext.py" > "$PRIVATE/split_wikitext.py"
(cd "$PRIVATE" && sha256sum -c main-freeze.sha256)
read -r FREEZE_SHA FREEZE_NAME < "$PRIVATE/main-freeze.sha256"
test "$FREEZE_NAME" = main-freeze.json
jq -e '
  .protocol == "mosaic26-equal-byte-freeze-r1" and
  .test_execution == "cpu_fp32" and
  .primary == ["abc", "tree"] and
  .seeds == [25, 26, 27] and
  .extension.seeds == [28, 29] and
  (.direct | length) == 4 and
  (.runs | length) == 41 and
  ([.runs[].weight_sha256] | unique | length) == 41 and
  ([.test_candidate_seeds[] | length] | add) == 41
' "$PRIVATE/main-freeze.json" >/dev/null
```

Проверить локальные журналы и веса штатным оператором без `--corpus`.
`INVENTORY` — существующая локальная ведомость E с путями `log` и
`weights` для каждого ID. Если её нужно собрать, использовать
`--weight-cache` для кэшей E и `--handoffs` для каталога с журналами
по ID. Для ранних пакетов можно указать несколько `--weight-cache`.
При чтении новых журналов из Git извлекать из `mosaic26/e` только
соответствующие журналы исходного обучения. Путь `log_path` в
фиксации описывает источник C. Оператор E проверяет SHA собственного файла
из ведомости и использует его локальный путь. Штатный ответ — 41
`ready_checkpoints` и тот же SHA фиксации.

```sh
python -B -m mosaic26.e.frozen_cpu \
  "$PRIVATE/main-freeze.json" "$INVENTORY" \
  "$PRIVATE/audit_byte_lm.py" "$PRIVATE/paired.py" "$PRIVATE/eval" \
  --freeze-sha256 "$FREEZE_SHA"
```

После успешной проверки и в утверждённом окне CPU воспроизвести разбиение
из предоставленного E источника. `LEGACY` — каталог с локальным
`train.parquet` и исходным разбиением XXV. Сначала сверить SHA построителя
и исходной квитанции. Затем сравнить обе записи cal/test из локальной
квитанции с фиксацией. Команда с `--corpus` повторно проверяет SHA и объём
теста и пишет постатейный результат только в закрытый каталог E.

```sh
jq -r '.artifacts.split_builder.sha256 + "  split_wikitext.py",
       .data.receipt_sha256 + "  split-receipt.json"' \
  "$PRIVATE/main-freeze.json" > "$PRIVATE/data-code.sha256"
(cd "$PRIVATE" && sha256sum -c data-code.sha256)
python -B "$PRIVATE/split_wikitext.py" "$LEGACY" "$PRIVATE/data" \
  > "$PRIVATE/rebuild-receipt.log"
jq -e --slurpfile local "$PRIVATE/data/split-receipt.json" '
  .data.cal == $local[0].splits.cal and .data.test == $local[0].splits.test
' "$PRIVATE/main-freeze.json" >/dev/null
python -B -m mosaic26.e.frozen_cpu \
  "$PRIVATE/main-freeze.json" "$INVENTORY" \
  "$PRIVATE/audit_byte_lm.py" "$PRIVATE/paired.py" "$PRIVATE/eval" \
  --freeze-sha256 "$FREEZE_SHA" --corpus "$PRIVATE/data/test.bin"
```

При повторе сохранить тот же `PRIVATE`, ту же фиксацию и ведомость.
Оператор использует готовые результаты только при совпадении SHA.
В Git возвращаются разрешённые агрегаты и сводная квитанция со SHA
фиксации и числом завершённых моделей. Веса, тестовые окна, ID статей,
локальная ведомость путей и постатейные результаты остаются у E.
