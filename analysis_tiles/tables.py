"""Readable counterparts of the numerical CSVs."""
from .metrics import table, aggregate


def summaries(out, groups, graphs, effects):
    rows = []
    lines = ["# Качество и стоимость", "",
             "Число после буквы указывает размер словаря исходной S. "
             "Если размер поля не указан, использовано 8×12. "
             "В столбце «Типы» указано фактическое число наборов весов плиток. "
             "Щелчок по имени графа открывает схему. В строках M указана ширина скрытых слоёв.",
             "", "Показаны средние MSE и медианы ресурсов по трём повторам. Пилот выполнен один раз. "
             "Память в МиБ приведена для пика выделенной / зарезервированной памяти PyTorch.",
             "", "| Модель | Типы | Вхождения | Параметры | MAC | Val | Test | OOD | Обучение, с | Всего, с | МиБ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, group in groups.items():
        g = graphs[label]
        dense = "hidden_dim" in g
        row = aggregate(label, group)
        row.update(depth=g.get("depth"), width=g.get("width"), hidden_dim=g.get("hidden_dim"),
                   shapes=len({(t["d"], t["w"]) for t in g.get("types", [])}),
                   types=len(g.get("types", [])), occurrences=len(g.get("placements", [])))
        rows.append(row)
        name = f'{label} (h={g["hidden_dim"]})' if dense else f'[{label}]({label}.svg)'
        lines.append(f'| {name} | {row["types"]} | {row["occurrences"]} | {row["params"]} | '
                     f'{row["macs"]} | {row["val_mse"]:.5f} | {row["test_mse"]:.5f} | '
                     f'{row["ood_mse"]:.5f} | {row["train_s_median"]:.2f} | '
                     f'{row["wall_s_median"]:.2f} | {row["peak_allocated_bytes_median"]/2**20:.1f}'
                     f' / {row["peak_reserved_bytes_median"]/2**20:.1f} |')
    table(out / "summary.csv", rows)
    lines += ["", "## Парные разности", "",
              "Вторая модель минус первая. Отрицательная разность означает меньшую ошибку у второй. "
              "Рядом со средней разностью приведены минимум и максимум по трём seed. "
              "Это наблюдаемый разброс, а не доверительный интервал. В столбцах «Победы» "
              "ничья не засчитывается.", "",
              "| Первая → вторая | Δ Test [мин, макс] | Победы | Δ OOD [мин, макс] | Победы |",
              "|---|---:|---:|---:|---:|"]
    for e in effects:
        cells = [f'{e["reference"]} → {e["candidate"]}']
        for key in ("test_mse", "ood_mse"):
            cells += [f'{e[key]:+.5f} [{e[key+"_min"]:+.5f}, {e[key+"_max"]:+.5f}]',
                      f'{e[key+"_wins"]}/{e["n"]}']
        lines.append("| " + " | ".join(cells) + " |")
    (out / "tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
