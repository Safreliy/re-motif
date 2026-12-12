"""Render the RTX 5070 Ti report from GPU JSONL artifacts (stdlib only)."""

import argparse
from dataclasses import dataclass
from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from string import Template


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/gpu_5070ti"
ARCHIVE = ROOT / "results/lm_large"
TEMPLATE = Path(__file__).with_name("lm_gpu_report.html")
MODELS = {
    "dense": ("Dense", "#19558d", "", (6_693_376, 0, 0, 4_456_448, 8_704)),
    "motif_small": ("Shared-8", "#006f63", "7 4", (6_498_304, 8, 16, 5_242_880, 24_576)),
    "motif_untied": ("Раздельные веса", "#a44220", "2 4", (7_504_384, 128, 1, 5_242_880, 24_576)),
    "motif_small_fast": ("Shared-8 (ускоренный)", "#6b428e", "9 3 2 3", None),
}
COMPARISONS = (
    ("motif_small", "dense"), ("motif_small", "motif_untied"), ("motif_untied", "dense")
)
PRIMARY_MODELS = {model for pair in COMPARISONS for model in pair}
EXPECTED_SEEDS = range(42, 47)
T_CRITICAL_95 = {2: 12.706205, 3: 4.302653, 4: 3.182446, 5: 2.776445}
REGIMES = {"time": "Равное время", "bytes": "Равные байты"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def number(value, places=0, signed=False):
    if value is None:
        return "—"
    if value == 0:
        value = abs(value)
    sign = "+" if signed else ""
    return f"{value:{sign},.{places}f}".replace(",", "\u202f").replace(".", ",").replace("-", "−")


def display_model(model):
    return MODELS.get(model, (model,))[0]


def link(path, name=None):
    relative = Path(path).resolve().relative_to(ROOT).as_posix()
    return f'<a href="{escape(relative)}">{escape(name or relative)}</a>'


def table(headers, rows, caption, extra_class="", table_id=None):
    head = "".join(f'<th scope="col">{item}</th>' for item in headers)
    body = []
    for row in rows:
        cells = []
        for column, value in enumerate(row):
            tag = "th" if column == 0 else "td"
            scope = ' scope="row"' if column == 0 else ""
            css = ' class="best"' if isinstance(value, Best) else ""
            cells.append(f"<{tag}{scope}{css}>{value}</{tag}>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    tag = f' id="{table_id}"' if table_id else ""
    return (
        f'<div class="scroll {extra_class}" role="region" tabindex="0" aria-label="{escape(caption)}">'
        f'<table{tag}><caption>{escape(caption)}</caption><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table></div>'
    )


class Best(str):
    """A formatted table cell containing the best comparable value."""


@dataclass
class Run:
    path: Path
    config: dict
    history: list
    final: dict
    test: dict
    blocks: list

    @property
    def model(self):
        return self.config["model"]

    @property
    def seed(self):
        return self.config["seed"]

    @property
    def regime(self):
        return self.config["regime"]

    @property
    def bpb(self):
        reported = self.test.get("test_bpb", self.test.get("bpb", self.final.get("test_bpb")))
        nats = self.test.get("test_nats", self.test.get("nats", self.final.get("test_nats")))
        if nats is None:
            return reported
        result = nats / math.log(2)
        if reported is not None and not math.isclose(result, reported, abs_tol=1e-7, rel_tol=0):
            raise ValueError(f"{self.path}: test nats and BPB disagree")
        return result

    @property
    def val_bpb(self):
        reported = self.final.get("val_bpb")
        if not self.history or self.final.get("step") != self.history[-1]["step"]:
            return reported
        point = self.history[-1]
        score = point["nats"] / math.log(2) if "nats" in point else point["bpb"]
        if reported is not None and not math.isclose(score, reported, abs_tol=1e-7, rel_tol=0):
            raise ValueError(f"{self.path}: final validation differs from history")
        return score

    @property
    def seconds(self):
        return self.final.get("train_seconds")

    @property
    def targets(self):
        return self.final.get("targets")

    @property
    def speed(self):
        if self.seconds and self.targets is not None:
            return self.targets / self.seconds
        return None

    @property
    def parameters(self):
        return self.final.get("parameters", self.config.get("parameters"))

    @property
    def deviation(self):
        budget = self.config.get("budget_seconds")
        if self.seconds is not None and budget is not None:
            return self.seconds - budget
        return None

    @property
    def eligible(self):
        if not self.final.get("schedule_complete") or self.bpb is None:
            return False
        if self.regime == "bytes":
            budget = self.config.get("budget_targets")
            return budget is not None and self.targets == budget
        tolerance = self.config.get("tolerance_seconds")
        return tolerance is not None and self.deviation is not None and abs(self.deviation) <= tolerance


def read_run(path, regime):
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    configs = [row for row in rows if row.get("event") == "config"]
    if len(configs) != 1:
        raise ValueError(f"{path}: expected one config, found {len(configs)}")
    config = configs[0]
    if config["regime"] != regime:
        raise ValueError(f"{path}: regime mismatch")
    final = {}
    test = {}
    history = []
    blocks = []
    for row in rows:
        for field in ("run_id", "regime", "model", "seed"):
            if row.get(field, config.get(field)) != config.get(field):
                raise ValueError(f"{path}: {field} mismatch")
        if row.get("event") == "final":
            if final:
                raise ValueError(f"{path}: more than one final")
            final = row
        if row.get("event") == "val":
            if "nats" in row and not math.isclose(row["nats"] / math.log(2), row["bpb"], abs_tol=1e-7, rel_tol=0):
                raise ValueError(f"{path}: validation nats and BPB disagree")
            history.append(row)
        if row.get("event") == "train":
            blocks.append(row)
        if row.get("event") == "test":
            if test:
                raise ValueError(f"{path}: more than one test")
            test = row
    for field in ("step", "train_seconds", "targets"):
        values = [point[field] for point in history]
        if any(right <= left for left, right in zip(values, values[1:])):
            raise ValueError(f"{path}: non-monotonic validation {field}")
        if values and field in final and values[-1] > final[field]:
            raise ValueError(f"{path}: validation beyond final {field}")
    if test and (not final or any(test.get(key, final.get(key)) != final.get(key)
                                   for key in ("step", "targets", "train_seconds"))):
        raise ValueError(f"{path}: test does not belong to the final model")
    run = Run(path, config, history, final, test, blocks)
    if final.get("schedule_complete"):
        for key, expected in (
            ("step", config.get("steps_planned")),
            ("targets", config.get("budget_targets")),
            ("lr", config.get("terminal_lr")),
        ):
            if expected is not None and final.get(key) != expected:
                raise ValueError(f"{path}: final {key} does not match schedule")
    if final and blocks:
        for key in ("step", "targets", "train_seconds"):
            if final.get(key) != blocks[-1].get(key):
                raise ValueError(f"{path}: final {key} differs from the last training record")
    if run.speed is not None and "bytes_per_second" in final:
        if not math.isclose(run.speed, final["bytes_per_second"], rel_tol=1e-7, abs_tol=0):
            raise ValueError(f"{path}: throughput differs from targets / training time")
    return run


def read_series(root):
    return {
        regime: [read_run(path, regime) for path in sorted((root / regime).glob("*.jsonl"))]
        for regime in REGIMES
    }


def pair_deltas(runs, left, right):
    indexed = {}
    for run in runs:
        if run.eligible:
            key = run.seed, run.model
            if key in indexed:
                raise ValueError(f"Duplicate eligible runs: {indexed[key].path}, {run.path}")
            indexed[key] = run
    pairs = {}
    for seed in EXPECTED_SEEDS:
        a, b = indexed.get((seed, left)), indexed.get((seed, right))
        if not a or not b:
            continue
        if a.regime == "time":
            trio = [indexed.get((seed, model)) for model in PRIMARY_MODELS]
            if not all(trio):
                continue
            tolerance = min(run.config["tolerance_seconds"] for run in trio)
            times = [run.seconds for run in trio]
            budgets = {run.config["budget_seconds"] for run in trio}
            orders = {run.config.get("order_sha256") for run in trio}
            if len(orders) > 1:
                raise ValueError(f"Mismatched training order for seed {seed}")
            if len(budgets) != 1 or max(times) - min(times) > tolerance:
                continue
        elif a.targets != b.targets:
            continue
        elif a.config.get("order_sha256") != b.config.get("order_sha256"):
            raise ValueError(f"Mismatched training order for seed {seed}")
        pairs[seed] = a, b
    return pairs


def paired_statistics(pairs):
    values = [a.bpb - b.bpb for a, b in pairs.values()]
    if len(values) < 2:
        return mean(values) if values else None, None, None
    center, deviation = mean(values), stdev(values)
    width = T_CRITICAL_95[len(values)] * deviation / math.sqrt(len(values))
    return center, deviation, (center - width, center + width)


def describe_delta(pairs):
    center, deviation, bounds = paired_statistics(pairs)
    interval = f"[{number(bounds[0], 5, True)}; {number(bounds[1], 5, True)}]" if bounds else "—"
    return number(center, 5, True), number(deviation, 5), interval


def answer(runs, has_byte_pairs):
    chunks = []
    headings = ("Превзошёл ли Shared-8 Dense?", "Что дало разделение весов?")
    for (left, right), heading in zip(COMPARISONS, headings):
        pairs = pair_deltas(runs, left, right)
        if pairs:
            average, scatter, interval = describe_delta(pairs)
            a_mean = mean(a.bpb for a, _ in pairs.values())
            b_mean = mean(b.bpb for _, b in pairs.values())
            direction = "ниже" if a_mean < b_mean else "выше" if a_mean > b_mean else "тем же"
            wins = sum(a.bpb < b.bpb for a, b in pairs.values())
            if right == "dense":
                conclusion = "Shared-8 выиграл" if a_mean < b_mean else "Dense выиграл" if a_mean > b_mean else "Средние совпали"
                statement = (
                    f"{conclusion} в среднем по завершённым запускам. Shared-8 получил "
                    f"<b>{number(a_mean, 5)}</b> test BPB, Dense — <b>{number(b_mean, 5)}</b>. "
                )
            else:
                statement = (
                    f"При сохранённых фазах и равном времени средний test BPB у Shared-8 был {direction}. "
                    f"<b>{number(a_mean, 5)}</b> у Shared-8, <b>{number(b_mean, 5)}</b> у контроля. "
                )
            statement += f"Парная разность <b>{average}</b> BPB. "
            if right == "motif_untied":
                shared_targets = mean(shared.targets for shared, _ in pairs.values())
                separate_targets = mean(separate.targets for _, separate in pairs.values())
                relative_difference = (shared_targets / separate_targets - 1) * 100
                if relative_difference > 0:
                    statement += f"К этому моменту Shared-8 обработал в среднем на {number(relative_difference, 2)}% больше целей. "
                elif relative_difference < 0:
                    statement += f"К этому моменту Shared-8 обработал в среднем на {number(abs(relative_difference), 2)}% меньше целей. "
                if has_byte_pairs:
                    statement += 'См. <a href="#bytes-pairs">сравнение при равных байтах</a>. '
            a_seconds = mean(a.seconds for a, _ in pairs.values())
            b_seconds = mean(b.seconds for _, b in pairs.values())
            if len(pairs) == 1:
                statement += (f"Seed {next(iter(pairs))}, время {number(a_seconds, 2)} "
                              f"и {number(b_seconds, 2)} с соответственно. ")
            else:
                if wins == len(pairs):
                    statement += f"Shared-8 лучше во всех {len(pairs)} парах. "
                elif all(a.bpb > b.bpb for a, b in pairs.values()):
                    statement += f"{escape(display_model(right))} лучше во всех {len(pairs)} парах. "
                else:
                    statement += f"Shared-8 лучше в {wins} из {len(pairs)} пар. "
                statement += f"Среднее время {number(a_seconds, 2)} и {number(b_seconds, 2)} с соответственно. "
                statement += f"SD {scatter}, 95% t-интервал {interval}."
                _, _, bounds = paired_statistics(pairs)
                if bounds[0] <= 0 <= bounds[1]:
                    statement += " Интервал включает ноль."
            if len(pairs) < 3:
                statement += " Доступно меньше трёх полных пар."
        else:
            statement = "Нет завершённых и сопоставимых пар с test BPB. Ответ по новому эксперименту пока не измерен."
        chunks.append(f'<div class="card"><h3>{heading}</h3><p>{statement}</p></div>')
    return '<div class="cards">' + "".join(chunks) + "</div>"


def equal_bytes_answer(runs):
    parts = []
    for left, right in COMPARISONS[:2]:
        pairs = pair_deltas(runs, left, right)
        if not pairs:
            continue
        delta, _, interval = describe_delta(pairs)
        a = mean(shared.bpb for shared, _ in pairs.values())
        b = mean(reference.bpb for _, reference in pairs.values())
        contrast = f"{display_model(left)} − {display_model(right)}"
        text = (
            f"{escape(contrast)} — <b>{delta}</b> BPB "
            f"({number(a, 5)} против {number(b, 5)}, n = {len(pairs)}"
        )
        if len(pairs) > 1:
            text += f", 95% t-интервал {interval}"
        parts.append(text + ").")
    if not parts:
        return ""
    budgets = {run.targets for run in runs if run.eligible}
    equal_size = f" На модель пришлось {number(budgets.pop())} целевых байтов." if len(budgets) == 1 else ""
    dense_pairs = pair_deltas(runs, *COMPARISONS[0])
    penalty = ""
    if dense_pairs:
        s_time = mean(shared.seconds for shared, _ in dense_pairs.values())
        d_time = mean(dense.seconds for _, dense in dense_pairs.values())
        penalty = (
            f" Среднее время Shared-8 — {number(s_time, 2)} с против {number(d_time, 2)} с у Dense "
            f"({number(s_time / d_time, 2)}×)."
        )
    return (
        '<aside class="callout"><p><b>Новые запуски при равных байтах.</b>'
        f'{equal_size} {" ".join(parts)}{penalty} <a href="#bytes-pairs">Парные разности по seed</a></p></aside>'
    )


def architectures(runs):
    rows = []
    for model, (name, _, _, expected) in MODELS.items():
        measured = {r.parameters for r in runs if r.model == model and r.parameters is not None}
        if expected is None and not measured:
            continue
        if expected is not None:
            parameters, banks, uses, macs, silu = expected
            if measured and measured != {parameters}:
                raise ValueError(f"{model}: logged parameters {measured}, expected {parameters}")
        else:
            parameters, banks, uses, macs, silu = min(measured), None, None, None, None
        rows.append([name] + [number(v) for v in (parameters, banks, uses, macs, silu)])
    headings = ["Модель", "Параметры", "Банки весов", "Размещений на банк", "FFN MAC/байт", "SiLU/байт"]
    return table(headings, rows, "Аналитические характеристики FFN при контексте 256")


def selected_runs(regime, runs):
    if regime == "time":
        seeds = pair_deltas(runs, *COMPARISONS[0])
        return [run for run in runs if run.eligible and run.seed in seeds and run.model in PRIMARY_MODELS]
    return [run for run in runs if run.eligible]


def attempt_summary(root):
    gates = sorted((root / "attempts/time").glob("s*/a*/gate.json"))
    if not gates:
        return ""
    rows = []
    for path in gates:
        gate = read_json(path)
        measurements = gate["train_seconds"]
        times = list(measurements.values())
        spread = max(times) - min(times)
        tolerance = gate["tolerance_seconds"]
        outside = [model for model, seconds in measurements.items() if abs(seconds - gate["budget_seconds"]) > tolerance]
        allowed = spread <= tolerance and not outside
        reasons = []
        if outside:
            reasons.append(f"Вне индивидуального допуска — {', '.join(display_model(model) for model in outside)}")
        if spread > tolerance:
            reasons.append(f"Размах больше {number(tolerance, 2)} с")
        if gate["accepted"] != allowed or not math.isclose(spread, gate["spread_seconds"], abs_tol=1e-7):
            raise ValueError(f"{path}: inconsistent time gate")
        order = " → ".join(display_model(model) for model in gate["training_order"])
        label = f"{gate['seed']} · {path.parent.name}"
        rows.append([
            link(path, label), escape(order), *[number(measurements[model], 2) for model in MODELS if model in PRIMARY_MODELS],
            number(spread, 2), Best("Принята") if allowed else "Отказ",
            escape(". ".join(reasons)) if reasons else "В допуске",
        ])
    return (
        "<h3>Проверка допуска и повторы</h3>"
        "<p>В строке указаны последние доступные конечные точки трёх моделей. "
        "В столбце порядка перечислены только запуски, выполненные в этом раунде. "
        "Число шагов для повторов корректируется по измеренному времени.</p>"
        + table(["Seed · раунд", "Порядок в раунде", "Dense, с", "Shared-8, с", "Раздельные веса, с", "Размах, с", "Допуск", "Причина"],
                rows, "Проверки времени до оценки test", table_id="time-attempts")
    )


def endpoint_summary(regime, chosen):
    rows = []
    if not chosen:
        return ""
    for model in MODELS:
        group = [run for run in chosen if run.model == model]
        if not group:
            continue
        rows.append((
            display_model(model), len(group), mean(run.bpb for run in group),
            mean(run.seconds for run in group), mean(run.speed for run in group),
            max((run.final.get("peak_vram_bytes") or 0) / 2**30 for run in group),
        ))
    best_bpb = min(row[2] for row in rows)
    fastest = max(row[4] for row in rows)
    cells = [[name, str(n), Best(number(score, 5)) if score == best_bpb else number(score, 5),
              number(seconds, 2), Best(number(speed)) if speed == fastest else number(speed),
              number(peak or None, 3)] for name, n, score, seconds, speed, peak in rows]
    caption = f"{REGIMES[regime]}. Сводка по принятым запускам"
    return table(["Модель", "Запусков", "Средний Test BPB", "Среднее время, с",
                  "Средняя скорость, байт/с", "Макс. пик, ГиБ"], cells, caption,
                 table_id=f"{regime}-summary")


def endpoints(regime, runs):
    chunks = [f"<h3>{REGIMES[regime]}</h3>"]
    if not runs:
        return chunks[0] + '<p class="muted">Журналы этой серии пока отсутствуют.</p>'
    chosen = selected_runs(regime, runs)
    chunks.append(endpoint_summary(regime, chosen))
    by_seed = {}
    for run in chosen:
        if run.eligible and run.model in PRIMARY_MODELS:
            by_seed.setdefault(run.seed, []).append(run)
    rows = []
    for run in sorted(runs, key=lambda r: (r.seed, list(MODELS).index(r.model) if r.model in MODELS else len(MODELS))):
        final = run.final
        seed_group = by_seed.get(run.seed, [])
        comparables = [
            item for item in seed_group if item is not run
            and run.seed in pair_deltas(runs, run.model, item.model)
        ]
        values = [item.bpb for item in comparables] + [run.bpb]
        bpb = number(run.bpb, 5)
        if run.eligible and len(comparables) >= 1 and run.bpb == min(values):
            bpb = Best(bpb)
        if not final or not final.get("schedule_complete"):
            status = "Расписание не завершено"
        elif regime == "time" and abs(run.deviation) > run.config["tolerance_seconds"]:
            status = "Вне допуска"
        elif regime == "bytes" and run.targets != run.config.get("budget_targets"):
            status = "Вне бюджета байтов"
        elif run.bpb is None:
            status = "Test отсутствует"
        elif run in chosen:
            status = "Принят"
        else:
            status = "Тройка не включена"
        vram = final.get("peak_vram_bytes")
        run_label = f"{link(run.path, display_model(run.model))} · {run.seed}"
        if sum(other.model == run.model and other.seed == run.seed for other in runs) > 1:
            run_label += f'<br><code>{escape(run.path.stem)}</code>'
        rows.append([
            run_label, bpb,
            number(run.val_bpb, 5), number(run.seconds, 2), number(run.deviation, 2, True),
            number(run.targets), number(run.speed), number(vram / 2**30 if vram else None, 3),
            number(final.get("step")), number(run.parameters), status,
        ])
    headings = ["Модель · seed", "Test BPB", "Val BPB", "Обучение, с", "Δ бюджета, с",
                "Цели, байт", "Байт/с", "Пик, ГиБ", "Шаги", "Параметры", "Статус"]
    chunks.append(table(headings, rows, f"{REGIMES[regime]}. Конечные метрики, все доступные seed",
                        table_id=f"{regime}-endpoints"))
    chunks.append(
        '<p class="muted small">Пик VRAM — максимум памяти, выделенной аллокатором PyTorch во время '
        'измеряемых обновлений. Байт/с — число целей, делённое на время обучения.</p>'
    )
    available = {run.seed for run in runs}
    missing = [seed for seed in EXPECTED_SEEDS if seed not in available]
    if missing:
        chunks.append(f'<p class="muted small">Без журналов для seed {", ".join(map(str, missing))}.</p>')
    timing = [
        [f"{escape(display_model(r.model))} · {r.seed}"]
        + [number(r.final.get(key), 3) for key in ("compile_seconds", "warmup_seconds", "eval_seconds")]
        + [number(r.test.get("test_seconds", r.test.get("eval_seconds", r.final.get("test_seconds"))), 3)]
        for r in sorted(runs, key=lambda r: (r.seed, r.model))
    ]
    chunks.append(table(["Модель · seed", "Компиляция, с", "Прогрев GPU, с", "Оценка в журнале, с", "Отдельный test, с"],
                        timing, f"{REGIMES[regime]}. Время этапов по журналам", table_id=f"{regime}-timing"))
    paired = []
    for left, right in COMPARISONS:
        pairs = pair_deltas(runs, left, right)
        average, scatter, interval = describe_delta(pairs)
        values = [number(pairs[s][0].bpb - pairs[s][1].bpb, 5, True) if s in pairs else "—" for s in EXPECTED_SEEDS]
        paired.append([f"{display_model(left)} − {display_model(right)}", *values, str(len(pairs)), average, scatter, interval])
    chunks.append(table(["Разность test BPB", *map(str, EXPECTED_SEEDS), "Пар", "Средняя", "Выборочное SD",
                         "95% t-интервал"], paired, f"{REGIMES[regime]}. Парные разности по seed", table_id=f"{regime}-pairs"))
    if regime == "time":
        chunks.append('<p class="muted small">В парные разности входят принятые тройки с test.</p>')
    return "".join(chunks)


def legend(models):
    items = []
    for model in [*MODELS, *sorted(models - MODELS.keys())]:
        if model not in models:
            continue
        label, color, dash, _ = MODELS.get(model, (model, "#435264", "", None))
        style = "dashed" if dash.startswith(("7", "9")) else "dotted" if dash else ""
        items.append(f'<li><span class="swatch {style}" style="--model:{color}"></span>{escape(label)}</li>')
    return '<ul class="legend">' + "".join(items) + "</ul>"


def ticks(low, high):
    raw_step = (high - low) / 4
    scale = 10 ** math.floor(math.log10(raw_step))
    step = next(unit * scale for unit in (1, 2, 2.5, 5, 10) if unit * scale >= raw_step)
    return [j * step for j in range(math.ceil(low / step), math.floor(high / step) + 1)]


def chart(series, x_label, y_label, heading, caption, scatter=False):
    points = [xy for _, _, values in series for xy in values]
    if not points:
        return ""
    x_values, y_values = zip(*points)
    x_padding = (max(x_values) - min(x_values) or max(x_values, default=1) or 1) * .09
    y_padding = (max(y_values) - min(y_values) or .01) * .13
    x_low = max(0, min(x_values) - x_padding) if scatter else 0
    x_high = max(x_values) + x_padding
    y_low = max(0, min(y_values) - y_padding)
    y_high = max(y_values) + y_padding
    x0, y0, width, height = 77, 14, 381, 230
    x_bottom = x0 + width
    y_bottom = y0 + height

    def x(value):
        return x0 + width * (value - x_low) / (x_high - x_low)

    def y(value):
        return y0 + height * (y_high - value) / (y_high - y_low)

    svg = [
        f'<svg viewBox="0 0 475 296" role="img" aria-label="{escape(heading)}. '
        f'{escape(x_label)}. {escape(y_label)}." xmlns="http://www.w3.org/2000/svg">',
        '<g font-family="system-ui, sans-serif" font-size="13" fill="#33475b">',
    ]
    for value in ticks(y_low, y_high):
        yp = y(value)
        svg.append(f'<path d="M{x0} {yp:.2f}h{width}" fill="none" stroke="#dce5ed"/>')
        places = 4 if y_high - y_low < .025 else 3 if y_high - y_low < .1 else 2
        svg.append(f'<text x="{x0 - 7}" y="{yp + 4:.2f}" text-anchor="end">{number(value, places)}</text>')
    for value in ticks(x_low, x_high):
        xp = x(value)
        svg.append(f'<path d="M{xp:.2f} {y0}v{height}" fill="none" stroke="#e5edf4"/>')
        places = 1 if x_high - x_low < 100 else 0
        svg.append(f'<text x="{xp:.2f}" y="{y_bottom + 19}" text-anchor="middle">{number(value, places)}</text>')
    svg.append(f'<path d="M{x0} {y0}V{y_bottom}H{x_bottom}" fill="none" stroke="#778ba1"/>')
    svg.append(f'<text x="{x0 + width / 2}" y="286" text-anchor="middle">{escape(x_label)}</text>')
    svg.append(f'<text transform="translate(15 {y0 + height / 2}) rotate(-90)" text-anchor="middle">{escape(y_label)}</text>')
    for model, seed, values in series:
        label, color, dash, _ = MODELS.get(model, (model, "#435264", "", None))
        if len(values) > 1:
            coordinates = " ".join(f"{x(xv):.2f},{y(yv):.2f}" for xv, yv in values)
            svg.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="1.35" '
                       f'stroke-opacity=".63" stroke-dasharray="{dash}"/>')
        for index, (xv, yv) in enumerate(values):
            title = f"{label}, seed {seed} · {number(xv, 3)} · {number(yv, 6)} BPB"
            xp, yp = x(xv), y(yv)
            radius = 5 if scatter else 2.5 if index == len(values) - 1 else 1.35
            if scatter and model == "motif_small":
                mark = (f'<path d="M{xp:.2f} {yp - radius:.2f}l{radius} {radius}l-{radius} {radius}'
                        f'l-{radius} -{radius}Z" fill="{color}" stroke="white">')
                close = "</path>"
            elif scatter and model == "motif_untied":
                mark = (f'<rect x="{xp - radius:.2f}" y="{yp - radius:.2f}" '
                        f'width="{radius * 2}" height="{radius * 2}" fill="{color}" stroke="white">')
                close = "</rect>"
            else:
                mark = f'<circle cx="{xp:.2f}" cy="{yp:.2f}" r="{radius}" fill="{color}">'
                close = "</circle>"
            svg.append(f'{mark}<title>{escape(title)}</title>{close}')
    svg.append("</g></svg>")
    css = "figure wide" if scatter else "figure"
    return (f'<figure class="{css}"><h3>{escape(heading)}</h3>{"".join(svg)}'
            f'{legend({model for model, _, _ in series})}<figcaption>{escape(caption)}</figcaption></figure>')


def figures(regime, runs):
    chosen = selected_runs(regime, runs)
    history = [run for run in (chosen or runs) if run.history]
    if not history and not chosen:
        return ""
    title = f"<h3>{REGIMES[regime]}</h3>"
    scope = ("Траектории принятых запусков. " if chosen else "Доступные траектории незавершённой серии. ")
    result = [title, '<div class="figures">']
    for field, scale, axis, heading in (
        ("train_seconds", 1, "Время обучения, с", "Валидация по времени"),
        ("targets", 1_000_000, "Целевые байты, млн", "Валидация по объёму"),
    ):
        series = [(r.model, r.seed, [(p[field] / scale, p["bpb"]) for p in r.history]) for r in history]
        result.append(chart(
            series, axis, "Validation BPB", heading,
            scope + "Линия соединяет измеренные точки одного seed.",
        ))
    result.append("</div>")
    series = [(r.model, r.seed, [(r.speed / 1_000, r.bpb)]) for r in chosen if r.speed]
    result.append(chart(
        series, "Скорость обучения, тыс. байт/с", "Test BPB", "Скорость и итоговый Test BPB",
        "Один маркер на завершённый запуск в допуске. Для диаграммы предпочтительна область ниже и правее.",
        scatter=True,
    ))
    return "".join(result)


def archive():
    models = {"dense": "Dense", "motif": "32 типа", "motif_small": "8 типов"}
    scores = {}
    times = {}
    archive_seeds = range(42, 45)
    for variant in models:
        finals = [read_json(ARCHIVE / f"seed{seed}/{variant}.json") for seed in archive_seeds]
        scores[variant] = [item["test"]["nats"] / math.log(2) for item in finals]
        times[variant] = [item["final"]["seconds"] for item in finals]
    rows = []
    best = min(map(mean, scores.values()))
    for model, name in models.items():
        bpb, sd = mean(scores[model]), stdev(scores[model])
        score = f"{number(bpb, 5)} ± {number(sd, 5)}"
        rows.append([name, Best(score) if bpb == best else score, number(mean(times[model]), 2)])
    dense_time = mean(times["dense"])
    shared_time = mean(times["motif_small"])
    deltas = [s - d for s, d in zip(scores["motif_small"], scores["dense"])]
    shared_val = []
    dense_val = []
    for seed, cutoff in zip(archive_seeds, times["dense"]):
        base = ARCHIVE / f"seed{seed}"
        dense_val.append(read_json(base / "dense.json")["final"]["val"]["nats"] / math.log(2))
        raw = (base / "motif_small.jsonl").read_text().splitlines()
        intervals = [row for row in map(json.loads, raw) if "val" in row]
        lower, upper = next((a, b) for a, b in zip(intervals, intervals[1:]) if a["seconds"] <= cutoff <= b["seconds"])
        weight = (cutoff - lower["seconds"]) / (upper["seconds"] - lower["seconds"])
        nats = (1 - weight) * lower["val"]["nats"] + weight * upper["val"]["nats"]
        shared_val.append(nats / math.log(2))
    return (
        f"<p>Три seed (42–44), по 100&nbsp;663&nbsp;296 обучающих целей на модель. "
        f"8 типов достигли {number(mean(scores['motif_small']), 5)} test BPB "
        f"против {number(mean(scores['dense']), 5)} у Dense. "
        f"Средняя парная разность {number(mean(deltas), 5, True)} BPB, SD {number(stdev(deltas), 5)}. "
        f"Среднее время {number(shared_time, 2)} против {number(dense_time, 2)} с "
        f"(в {number(shared_time / dense_time, 2)} раза дольше).</p>"
        + table(["Архивная модель", "Test BPB ± SD", "Обучение, с"], rows,
                "WikiText-103. Равные байты, прежняя серия", table_id="archive-endpoints")
        + f"<p>Архивная интерполяция validation к времени Dense дала {number(mean(shared_val), 5)} "
          f"у 8 типов против {number(mean(dense_val), 5)} у Dense. "
          "У слотовой модели к этой точке ещё шло снижение learning rate. Test в этой точке не измерялся. "
          "При архивной повторной оценке с маской на seed 43 и 44 после исключения 7&nbsp;496 тестовых целей "
          "BPB вырос максимум на 0,00036 и порядок моделей в каждом seed сохранился. "
          '<a href="SWARM-REPORT.md">Архивный отчёт</a> · <a href="docs/lm_large.md">Методика</a> · '
          '<a href="LM_REVIEW.md">Независимый пересчёт</a> · <a href="results/lm_large/">Сырые журналы</a></p>'
    )


def calibrations(root):
    runs = [read_run(path, "calibration") for path in sorted((root / "calibration").glob("*.jsonl"))]
    if not runs:
        return "", None
    rows = []
    budgets = []
    for run in runs:
        blocks = run.blocks
        med = median(point["block_seconds"] / point["block_steps"] for point in blocks) if blocks else None
        if run.model == "dense" and len(blocks) == 3:
            budgets.append(round(12_288 * med))
        rows.append([
            f"{link(run.path, display_model(run.model))} · {run.seed}",
            str(len(blocks)), number(run.final.get("step")), number(run.targets), number(run.seconds, 3),
            number(med * 1000 if med else None, 3), number(run.speed),
        ])
    headers = ["Модель · seed", "Блоков", "Шаги", "Цели, байт", "Σ обучения, с", "Медиана, мс/шаг", "Байт/с"]
    intro = "<h3>Калибровка CUDA</h3><p>Скорость коротких прогонов измерялась без validation и test.</p>"
    calibrated_budget = budgets[0] if len(budgets) == 1 else None
    return (
        intro + table(headers, rows, "Калибровка. Медиана длительности шага по синхронизированным блокам",
                      table_id="calibration-endpoints"),
        calibrated_budget,
    )

def protocol(root, time_runs):
    calibration_table, calibrated_budget = calibrations(root)
    paths = [p for p in (ROOT / "docs/lm_rtx5070ti_protocol.md", root / "README.md") if p.is_file()]
    links = " · ".join(link(p) for p in sorted(paths))
    detail = (
        "<p>Запланированы парные seed 42–46 с чередованием порядка Dense, Shared-8 и раздельных весов. "
        "Общий бюджет выбирают по калибровке Dense без test, ориентир — время обучения на 100&nbsp;663&nbsp;296 "
        "целевых байтах. Расписание warmup и decay рассчитано на бюджет каждого запуска и должно завершиться к его концу. "
        "Параметры оптимизатора и форма расписания заданы протоколом. Validation служила для отслеживания качества, "
        "подбора по ней не проводили. Число шагов определяли по измеренному времени. "
        "CUDA синхронизируется для замера обучения, а компиляцию, начальный прогрев GPU и оценку фиксируют отдельно.</p>"
        "<p>В одном обновлении 32 окна по 256 целей. Разогрев learning rate занимает 7,5% шагов "
        "с округлением, затем косинусное снижение идёт от 0,001 до 0,0001. "
        "Измеряется настенное время синхронизированных интервалов с формированием батча на GPU, "
        "прямым и обратным проходом, ограничением нормы градиента и fused AdamW. "
        "После технического прогрева модель и оптимизатор инициализируются заново.</p>"
    )
    budgets = {(r.config.get("budget_seconds"), r.config.get("tolerance_seconds")) for r in time_runs}
    if calibrated_budget is not None:
        detail += (
            f"<p>Медиана времени шага Dense за три калибровочных блока × 12&nbsp;288 шагов даёт "
            f"<b>{calibrated_budget} с</b> после округления. Бюджет и допуск зафиксированы до основной серии. "
            f"Для допуска каждого запуска требовалось <b>{number(calibrated_budget, 0)} ± "
            f"{number(calibrated_budget * .02, 1)} с</b> обучения. Внутри seed дополнительно требовался "
            f"размах не более <b>{number(calibrated_budget * .02, 1)} с</b>. Test оценивали после допуска тройки.</p>"
        )
        if budgets and budgets != {(calibrated_budget, calibrated_budget * .02)}:
            raise ValueError(f"Time logs disagree with calibration: {budgets}")
    else:
        for budget, tolerance in sorted(budgets, key=str):
            if budget is not None:
                detail += (
                    f"<p>Журналы основной серии задают бюджет <b>{number(budget, 3)} с</b> "
                    f"и допуск <b>{number(tolerance, 3)} с</b>.</p>"
                )
    hardware = sorted({(r.config.get("device", ""), r.config.get("torch", ""), r.config.get("python", ""))
                       for r in time_runs if r.config.get("device")})
    for device, torch, python in hardware:
        detail += (f"<p>Окружение основной серии по журналам. {escape(device)}, "
                   f"PyTorch {escape(torch)}, Python {escape(python)}.</p>")
    if links:
        detail += f"<p>Зафиксированные инструкции и журнал методики. {links}</p>"
    readme = root / "README.md"
    if readme.is_file() and "--resume-first-attempt" in readme.read_text(encoding="utf-8"):
        first = root / "attempts/time/s44/a00"
        completed = first / "dense-s44.jsonl"
        resumed = first / "motif_small-s44.jsonl"
        if completed.is_file() and resumed.is_file():
            dense_time = datetime.fromisoformat(read_run(completed, "time").final["utc"])
            resume_time = datetime.fromisoformat(read_run(resumed, "time").config["utc"])
            gap = (resume_time - dense_time).total_seconds()
            gap_sentence = f"Пауза между записями составила {number(gap, 2)} с и не вошла во время обучения. "
        else:
            gap_sentence = ""
        detail += (
            "<p>На seed 44 SSH-сессия прервалась между моделями первого раунда. "
            "Оператор продолжил запуск с Shared-8. Независимый аудит побайтно сверил "
            "журналы уже завершённых Dense и контроля до и после восстановления. "
            f"{gap_sentence}Допуск по времени применили к полной тройке. {link(readme, 'Журнал процедуры')}</p>"
        )
    recovery = root / "s46-recovery.md"
    if recovery.is_file():
        detail += (
            "<p>На seed 46 во втором раунде сохранились полные точки Shared-8 и Dense. "
            "После передачи работы новому GPU-оператору выполнили ещё не начатый прогон с раздельными "
            "весами на 6&nbsp;888 шагах. Test оценили после допуска всей тройки. "
            f"{link(recovery, 'Протокол восстановления и хеши журналов')}</p>"
        )
    return detail + calibration_table


def reproduce(root, runs):
    candidates = [*selected_runs("time", runs), *runs]
    example = next((run for run in candidates if run.final and "steps_planned" in run.config
                    and run.config.get("budget_seconds") is not None), None)
    files = sorted(p for p in root.glob("*") if p.is_file() and p.suffix in {".md", ".json", ".jsonl", ".txt", ".log", ".csv", ".ps1", ".sha256"})
    entries = [link(path) for path in files]
    entries += [link(root / part) for part in ("calibration", "time", "bytes", "attempts") if (root / part).is_dir()]
    steps = (
        '<p>Для подготовки очищенных потоков с зафиксированными SHA‑256 используйте '
        '<code>python lm_large_data.py --out data_large_clean</code>. Команда загружает исходные данные '
        'WikiText-103. Для построения этого HTML корпус и веса не нужны.</p>'
    )
    auditor = ROOT / "audit_lm_5070ti.py"
    if auditor.is_file():
        steps += (
            f"<p>Независимый пересчёт использует сырые журналы и проверяет числа "
            f"в итоговых таблицах. {link(auditor, 'Скрипт аудита')}</p>"
            "<pre><code>python audit_lm_5070ti.py --report REPORT.html</code></pre>"
        )
    if example:
        config = example.config
        log = f"runs/reproduce/{example.model}-s{example.seed}.jsonl"
        flags = (f"--data data_large_clean --log {log} --regime time "
                 f"--model {example.model} --seed {example.seed}")
        command = (f"python train_lm_gpu_budget.py run {flags} --steps {config['steps_planned']} "
                   f"--budget-seconds {config['budget_seconds']} --tolerance-seconds {config['tolerance_seconds']}")
        steps += (
            "<p>Пример повторения измеренного запуска в окружении CUDA. "
            "Полный порядок моделей, шаги для остальных seed и допуски изложены в протоколе. "
            "Сначала сверяются времена всех моделей внутри seed, затем оцениваются финальные веса.</p>"
            f"<pre><code>{escape(command)}</code></pre>"
        )
        if example.bpb is not None:
            steps += f"<pre><code>python train_lm_gpu_budget.py test {escape(flags)}</code></pre>"
    return steps + ('<ul class="files">' + "".join(f"<li>{entry}</li>" for entry in entries) + "</ul>" if entries else "")


def inference_timings(path):
    data = read_json(path)
    strategies = {"shared8": "Shared-8", "packed_slots": "Упаковка слотов", "packed_grouped": "Группировка по типу", "dense": "Dense"}
    groups = {}
    graph_setups = []
    for row in data["rows"]:
        med = median(row["ms_per_call_samples"])
        if not math.isclose(med, row["ms_per_call_median"], abs_tol=1e-9, rel_tol=0):
            raise ValueError(f"{path}: inference median differs from raw samples")
        mode = row.get("execution", "eager")
        shape = row["case"], row["batch"], row["context"]
        medians = groups.setdefault(mode, {}).setdefault(shape, {})
        if row["model"] in medians:
            raise ValueError(f"{path}: repeated inference measurement for {mode}, {shape}, {row['model']}")
        medians[row["model"]] = med
        if row.get("cuda_graph_setup"):
            graph_setups.append(row["cuda_graph_setup"])
    device = escape(data["device"])
    processor = escape(data.get("processor", ""))
    precision = escape(data["precision"])
    threads = f"{number(data['threads'])} поток CPU, " if device == "cpu" else ""
    if data["weights"] == "shared_checkpoint_dense_synthetic":
        weights = "Для вариантов Shared-8 использован обученный чекпоинт, для Dense — синтетические веса."
    else:
        weights = "Для всех вариантов использованы синтетические веса."
    sections = [
        f"<p><b>{device.upper()} {processor}</b>. {precision.upper()}, "
        f"{threads}{number(data['samples'])} замеров на конфигурацию. "
        f"Входы синтетические. {weights} {link(path, 'Сырые времена')}</p>"
    ]
    for mode, medians in groups.items():
        rows = []
        for (case, batch, context), timings in sorted(medians.items(), key=lambda pair: (pair[0][0] != "prefill", pair[0])):
            best = min(timings.values())
            places = 2 if device == "cpu" else 3
            timings_cells = [
                Best(number(timings[variant], places))
                if timings.get(variant) == best else number(timings.get(variant), places)
                for variant in strategies
            ]
            rows.append([escape(case), str(batch), str(context), *timings_cells])
        label = "Eager" if mode == "eager" else "CUDA Graph replay"
        if mode == "eager" and "cuda_graph" in groups:
            label += " в сессии захвата графов"
        table_suffix = "" if mode == "eager" else "-graph"
        sections.append(table(
            ["Режим", "Батч", "Контекст, байт", *strategies.values()], rows,
            f"{device.upper()}, {label}. Медиана задержки, мс/вызов, меньше лучше",
            table_id=f"inference-{path.stem}{table_suffix}",
        ))
    if graph_setups:
        capture = [row["capture_and_sync_ms"] for row in graph_setups]
        sections.append(
            "<p>CUDA Graph измеряет replay при фиксированных формах и адресах. "
            f"Отдельная запись захвата с синхронизацией заняла от {number(min(capture), 2)} "
            f"до {number(max(capture), 2)} мс. "
            "Replay проверен относительно eager для каждого варианта на исходном входе и после замены последнего токена.</p>"
        )
        same_session = groups["eager"]
        replay = groups["cuda_graph"]
        decode = next((shape for shape in replay if shape[0] == "decode" and shape[1] == 1), None)
        if decode in same_session:
            before = same_session[decode]["shared8"]
            after = replay[decode]["shared8"]
            sections.append(
                f"<p>При decode с батчем 1 исходный Shared-8 в одной сессии занял "
                f"{number(before, 3)} мс в eager и {number(after, 3)} мс при replay. "
                f"Упаковка слотов дала {number(replay[decode]['packed_slots'], 3)} мс, "
                f"Dense — {number(replay[decode]['dense'], 3)} мс в том же replay.</p>"
            )
    return "".join(sections)


def inference_equivalence(path):
    data = read_json(path)
    device = data["device"].upper()
    suffix = "" if device == "CPU" else "-cuda"
    errors = []
    for precision in ("fp64", "fp32", "bf16"):
        cases = [case for case in data["exact"] if case["precision"] == precision]
        if not cases:
            continue
        maxima = []
        for metric in ("logits", "cached_logits", "hidden_input_gradient"):
            values = [case[metric]["max_abs"] for case in cases if metric in case]
            maxima.append(("0" if max(values) == 0 else format(max(values), ".3g").replace(".", ","))
                          if values else "—")
        errors.append([precision.upper(), *maxima])
    result = table(
        ["Точность", "Logits", "Logits с KV-кэшем", "Градиент по скрытому входу"], errors,
        f"Максимальное абсолютное отклонение от исходного Shared-8, синтетические входы, {device}",
        table_id=f"inference-equivalence{suffix}",
    )
    result += (
        f"<p>Эквивалентные в вещественной арифметике преобразования проверены на {escape(device)} с разной "
        f"точностью вычислений. {link(path, 'Выходы и градиенты')}</p>"
    )
    approximations = data.get("approximations", [])
    if approximations:
        names = {"drop_last": "Удаление последней фазы", "linear_last": "Линеаризация последней фазы",
                 "int8_weight": "Квантование фазовых весов в int8"}
        rows = [[names.get(case["strategy"], escape(case["strategy"])),
                 number(case["logits"]["relative_l2"], 5), number(100 * case["argmax_agreement"], 2)]
                for case in approximations]
        result += table(
            ["Приближение", "Отн. ошибка logits, L2", "Совпадение argmax, %"], rows,
            f"Приближения FP32. Сравнение с исходным Shared-8 на синтетическом входе, {device}",
            table_id=f"inference-approximations{suffix}",
        )
        result += "<p>Удаление и линеаризация последней фазы меняют выходы на синтетических входах.</p>"
    return result


def inference_validation(path):
    data = read_json(path)
    labels = {
        "shared8": "Shared-8", "packed_slots": "Упаковка слотов", "packed_grouped": "Группировка по типу",
        "int8_weight": "Имитация INT8", "drop_last": "Удаление фазы", "linear_last": "Линеаризация фазы",
    }
    base = data["models"]["shared8"]["bpb"]
    rows = []
    for name, model in data["models"].items():
        delta = model["bpb"] - base
        if not math.isclose(delta, model["delta_bpb_vs_shared8"], abs_tol=1e-9, rel_tol=0):
            raise ValueError(f"{path}: measured BPB delta does not match baseline")
        rows.append([
            labels.get(name, escape(name)), number(model["bpb"], 6), number(delta, 6, True),
            number(model["relative_l2_logit_delta"], 5), number(100 * model["argmax_agreement"], 2),
        ])
    return (
        f"<p>Один обученный чекпоинт Shared-8, {number(data['data']['targets'])} целей из начала validation, "
        f"точность {escape(data['precision'])}. {link(path, 'Сырые метрики подвыборки')}</p>"
        + table(["Вариант", "Val BPB", "Δ BPB", "Отн. ошибка logits, L2", "Совпадение argmax, %"], rows,
                f"Проверка инференса на подвыборке validation, {data['precision']}", table_id=f"inference-{path.stem}")
    )


def inference(gpu_root):
    root = ROOT / "experiments/inference/results"
    path = ROOT / "docs/lm_inference.md"
    sections = [
        "<h3>Расчёт вычислений</h3>",
        "<p>Группировка слотов по типу сохраняет все три SiLU и число матричных MAC, "
        "но переупорядочивает FFN-проекции и снимает сборку матриц по индексам при каждом вызове. "
        "Она хранит 67&nbsp;072 фазовых значений. Упаковка по слотам материализует "
        "1&nbsp;073&nbsp;152 значения и тоже сохраняет функцию в вещественной арифметике.</p>",
    ]
    if path.is_file():
        sections.append(f"<p>Реализация, методика и команды. {link(path, 'Отчёт об инференсе')}</p>")
    artifacts = sorted({*root.glob("*.json"), *(gpu_root / "inference").glob("*.json")})
    groups = {"equivalence": [], "timing": [], "validation": []}
    for file in artifacts:
        data = read_json(file)
        if "exact" in data:
            groups["equivalence"].append(file)
        elif "rows" in data:
            groups["timing"].append(file)
        elif "models" in data and "checkpoint_sha256" in data:
            groups["validation"].append(file)
    if groups["equivalence"]:
        sections.append("<h3>Проверка эквивалентности</h3>")
        sections.extend(inference_equivalence(file) for file in groups["equivalence"])
    if groups["validation"]:
        sections.append("<h3>Качество на обученных весах</h3>")
        sections.extend(inference_validation(file) for file in groups["validation"])
        sections.append(
            "<p>Изменения в таблицах относятся к одному чекпоинту и подвыборке validation. "
            "Веса имитации INT8 деквантуются перед умножениями, поэтому эти измерения описывают "
            "численную ошибку и BPB, а латентность вычислений INT8 требует отдельного ядра и замера.</p>"
        )
    initial_int8 = root / "initial_int8"
    if initial_int8.is_dir():
        sections.append(
            "<p>Исходную BF16-проверку имитации INT8 исключили из сводки. "
            "Из-за округления крайнее значение могло выйти за диапазон кодов. "
            "Исправленная реализация определяет масштабы в FP32 и ограничивает код диапазоном от −127 до 127. "
            f"{link(initial_int8, 'Исходная диагностическая запись')}</p>"
        )
    if groups["timing"]:
        sections.append("<h3>Измеренная скорость</h3>")
        sections.extend(inference_timings(file) for file in groups["timing"])
        if (root / "cpu.json") in groups["timing"]:
            sections.append("<p>На CPU упаковка слотов уменьшила измеренную медиану prefill. "
                            "В cached decode ускорение Shared-8 относительно исходной упаковки "
                            "меняло знак в зависимости от батча и способа упаковки.</p>")
    if not any(read_json(file)["device"].startswith("cuda") for file in groups["timing"]):
        sections.append('<p class="muted">Замера скорости инференса на RTX 5070 Ti здесь нет.</p>')
    return "".join(sections)


def interpretation(series):
    shared_versus_untied = COMPARISONS[1]
    time_pairs = pair_deltas(series["time"], *shared_versus_untied)
    byte_pairs = pair_deltas(series["bytes"], *shared_versus_untied)
    if not time_pairs and not byte_pairs:
        return ""
    bits = ["<h3>Что меняет разделение весов</h3>"]
    unequal_steps = [(seed, shared.final["step"], separate.final["step"])
                     for seed, (shared, separate) in time_pairs.items() if shared.final["step"] != separate.final["step"]]
    if unequal_steps:
        seed, n_shared, n_separate = unequal_steps[0]
        bits.append(
            f"<p>В режиме одинакового времени число шагов двух слотовых моделей различалось "
            f"в {len(unequal_steps)} из {len(time_pairs)} пар. "
            f"На seed {seed} Shared-8 прошёл {number(n_shared)} шагов, а контроль — {number(n_separate)}. "
            f"При 8&nbsp;192 целях на шаг разница составила {number(abs(n_shared - n_separate) * 8192)} байтов. "
            "Контраст в этой серии объединяет эффект общих весов и разницу в числе обновлений и увиденных целей.</p>"
        )
    if byte_pairs:
        bits.append(
            "<p>Равнобайтовая серия сохраняет одинаковое число обновлений, объём данных "
            "и трёхфазную схему. Остаются различия в числе уникальных параметров, способе суммирования "
            "градиентов, объёме состояния AdamW и фактическом времени выполнения.</p>"
        )
    return "".join(bits)


def recommendations(series):
    pairs = pair_deltas(series["time"], *COMPARISONS[0])
    if len(pairs) < 3:
        return ""
    delta, _, _ = paired_statistics(pairs)
    lead = "Dense" if delta > 0 else "Shared-8" if delta < 0 else None
    entries = []
    if lead:
        entries.append(
            f"<li>Для минимизации test BPB в измеренном бюджете RTX 5070 Ti ориентиром служит {lead}. "
            "Сравнение относится к реализованным моделям и расписаниям.</li>"
        )
    budgets = {shared.config["budget_seconds"] for shared, _ in pairs.values()}
    if len(budgets) == 1:
        budget = budgets.pop()
        required_speed = 100_663_296 / budget
        actual_speed = mean(shared.speed for shared, _ in pairs.values())
        if actual_speed < required_speed:
            entries.append(
                f"<li>Если цель — обработать 100&nbsp;663&nbsp;296 байтов за {number(budget, 0)} с, "
                f"целевая скорость Shared-8 составляет {number(required_speed)} байт/с. "
                f"Наблюдавшаяся средняя скорость — {number(actual_speed)} байт/с, "
                f"требуется примерно {number(required_speed / actual_speed, 2)}× по пропускной способности. "
                "Качество нового ускоренного варианта проверяется отдельным прогоном с полным расписанием.</li>"
            )
    return "<h3>Практические рекомендации</h3><ul>" + "".join(entries) + "</ul>" if entries else ""


def timing_variation(root):
    seed_dir = root / "attempts/time/s44"
    files = [
        [seed_dir / attempt / f"{model}-s44.jsonl" for attempt in ("a00", "a01")]
        for model in MODELS if model in PRIMARY_MODELS
    ]
    if not all(file.is_file() for pair in files for file in pair):
        return ""
    movements = []
    for model, pair in zip((model for model in MODELS if model in PRIMARY_MODELS), files):
        speeds = []
        for path in pair:
            blocks = read_run(path, "time").blocks
            median_ms = median(block["block_seconds"] / block["block_steps"] * 1_000 for block in blocks)
            speeds.append(number(median_ms, 3))
        movements.append(f"{display_model(model)} {speeds[0]} → {speeds[1]}")
    guides = " · ".join(link(seed_dir / attempt / "gate.json", f"Измерения {attempt}") for attempt in ("a00", "a01"))
    result = (
        "<p>На seed 44 медиана длительности шага по блокам обучения изменилась между a00 и a01. "
        f"{', '.join(movements)} мс/шаг. Пауза восстановления SSH была между измеряемыми интервалами. "
        f"{guides}</p>"
    )
    diagnostics = root / "diagnostics-time.jsonl"
    if diagnostics.is_file():
        count = sum(bool(line.strip()) for line in diagnostics.read_text(encoding="utf-8-sig").splitlines())
        result += (
            f"<p>Число дискретных снимков nvidia-smi — {count}. "
            "Температура, нагрузка, частоты и флаги ограничений известны только в моменты наблюдения. "
            f"Причина изменений времени блока осталась открытой. {link(diagnostics, 'Диагностика GPU')}</p>"
        )
    return result


def training_microbenchmark(root):
    files = sorted(root.rglob("hoisted_shared8_cuda.jsonl"))
    if not files:
        return ""
    parts = ["<h3>Микробенчмарк ускорения обучения</h3>"]
    for path in files:
        header, *records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        groups = {}
        for row in records:
            groups.setdefault(row["variant"], []).append(row)
        rates = {variant: median(row["bytes_per_second"] for row in group) for variant, group in groups.items()}
        cells = []
        for variant, group in groups.items():
            durations = [row["seconds"] / row["steps"] * 1000 for row in group]
            peaks = [row["peak_allocated_bytes"] for row in group if row["peak_allocated_bytes"] is not None]
            label = "Shared-8 с выборкой в начале" if variant == "hoisted_shared8" else display_model(variant)
            speed = number(rates[variant])
            if rates[variant] == max(rates.values()):
                speed = Best(speed)
            cells.append([escape(label), str(len(group)), number(median(durations), 3),
                          speed, number(max(peaks) / 2**30 if peaks else None, 3)])
        device = escape(header["device"])
        parts.append(
            f"<p>{device}, {escape(header['precision'])}. Синтетические шаги с одинаковой "
            f"конфигурацией батча для Dense и двух Shared-8. {link(path, 'Сырые замеры')}</p>"
        )
        parts.append(table(["Модель", "Раундов", "Медиана, мс/шаг", "Медиана, байт/с", "Макс. пик, ГиБ"],
                           cells, "Обучающий шаг. Измерения на синтетических входах"))
        if "hoisted_shared8" in rates and "motif_small" in rates:
            change = (rates["hoisted_shared8"] / rates["motif_small"] - 1) * 100
            original = {row["round"]: row["bytes_per_second"] for row in groups["motif_small"]}
            paired = [(row["bytes_per_second"] / original[row["round"]] - 1) * 100
                      for row in groups["hoisted_shared8"] if row["round"] in original]
            paired_text = (
                f"Медиана парных изменений по раундам {number(median(paired), 2, True)}%, "
                f"от {number(min(paired), 2, True)}% до {number(max(paired), 2, True)}%. " if paired else ""
            )
            parts.append(
                f"<p>Отношение медианных скоростей прототипа и Shared-8 даёт изменение "
                f"на {number(change, 2, True)}%. {paired_text}"
                "Влияние на test BPB за 130 с требует обучающих запусков с полным расписанием.</p>"
            )
    return "".join(parts)


def generate(root):
    series = read_series(root)
    train_runs = series["time"]
    all_runs = [run for values in series.values() for run in values]
    corpus = read_json(ARCHIVE / "seed42/manifest.json")["corpus"]
    hashes = table(
        ["Поток", "Байты", "SHA-256"],
        [[split, number(item["tokens"]), f'<code>{escape(item["sha256"])}</code>']
         for split, item in corpus["splits"].items()],
        "Ожидаемые SHA-256 очищенных двоичных потоков из архивного манифеста",
        "hash",
    )
    graphics = "".join(figures(regime, runs) for regime, runs in series.items())
    sample = len(pair_deltas(train_runs, *COMPARISONS[0]))
    expected_hashes = {name: item["sha256"] for name, item in corpus["splits"].items()}
    verified = set()
    for run in all_runs:
        hashes_in_config = {name: value["sha256"] for name, value in run.config.get("corpus", {}).items()}
        if "verified_test_sha256" in run.test:
            hashes_in_config["test"] = run.test["verified_test_sha256"]
        for name, digest in hashes_in_config.items():
            if digest != expected_hashes[name]:
                raise ValueError(f"{run.path}: unexpected {name} SHA-256")
        verified.update(hashes_in_config)
    if verified:
        splits = ", ".join(sorted(verified))
        hashes += f"<p>Записанные в новых журналах хеши {splits} совпали с архивным манифестом.</p>"
    limits = (
        "<p>Интервалы рассчитаны по парным разностям test BPB, средняя ± t<sub>0,975</sub> × SD/√n. "
        "Это описательные интервалы без поправки на несколько контрастов. При n = 1 дисперсия по seed "
        "не оценивается. Показанные цифры округлены после вычислений.</p>"
    )
    rejected = [run for run in train_runs if run.deviation is not None
                and abs(run.deviation) > run.config["tolerance_seconds"]]
    if rejected:
        limits += (f"<p>Попыток за пределами индивидуального допуска — {len(rejected)}. "
                   "Они присутствуют среди сырых конечных точек. Для повторов число шагов рассчитывали "
                   "по фактической скорости попытки.</p>")
    hoisted = ROOT / "docs/lm_hoisted_shared8.md"
    if hoisted.is_file():
        limits += (
            "<p>Отдельный кандидат ускорения обучения выносит выбор весов и смещений из каждого блока "
            "и сохраняет размеры bmm и три фазы. Логиты и небанковые градиенты совпали в синтетической "
            "проверке CPU FP64 и BF16, градиенты банка уложились в численный допуск. "
            f"{link(hoisted, 'Ускорение обучения и проверка градиентов')}</p>"
        )
    if any(not read_json(gate)["accepted"] for gate in (root / "attempts/time").glob("s*/a*/gate.json")):
        limits += ("<p>Часть раундов не уложилась в допуск по времени. Журналы фиксируют величину "
                   "отклонений. Причина изменения скорости между попытками осталась открытой.</p>")
    hoisted_status = root / "hoisted-test-cuda-status.json"
    if hoisted_status.is_file():
        status = read_json(hoisted_status)
        if status["device"] == "cuda" and status["exit_code"] == 0:
            limits += (
                "<p>Отдельный тест логитов и градиентов прототипа HoistedShared8 прошёл на CUDA. "
                f"Проверка CPU приведена выше. {link(hoisted_status, 'Статус проверки CUDA')}</p>"
            )
    limits += timing_variation(root)
    limits += training_microbenchmark(root)
    if not series["bytes"] and sample:
        limits += (
            "<p>Для разделения эффекта пропускной способности и эффекта числа обучающих целей "
            "нужны новые прогоны Shared-8 и контроля с полным расписанием на одном объёме данных.</p>"
        )
    if sample < 3:
        limits += ("<p>Сопоставимых пар Shared-8 и Dense с завершённым расписанием меньше трёх. "
                   "Доступный результат не позволяет оценить устойчивость преимущества при равном времени.</p>")
    else:
        limits += ("<p>Результат относится к одному профилю обучения на RTX 5070 Ti. "
                   "Для проверки малых эффектов нужны новые повторы и другие разбиения.</p>")
    fresh_bytes = equal_bytes_answer(series["bytes"])
    return Template(TEMPLATE.read_text(encoding="utf-8")).substitute(
        answer=answer(train_runs, bool(fresh_bytes)) + fresh_bytes, protocol=protocol(root, train_runs),
        dataset_revision=escape(corpus["revision"]), hashes=hashes, architectures=architectures(all_runs),
        endpoints="".join(endpoints(regime, runs) for regime, runs in series.items()) + attempt_summary(root),
        curves=graphics or '<p class="muted">Новые серии пока не содержат измеренных траекторий.</p>',
        limits=interpretation(series) + limits + recommendations(series), reproduce=reproduce(root, train_runs), archive=archive(), inference=inference(root),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=EXPERIMENT)
    parser.add_argument("--output", type=Path, default=ROOT / "REPORT.html")
    args = parser.parse_args()
    html = generate(args.input)
    args.output.write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
