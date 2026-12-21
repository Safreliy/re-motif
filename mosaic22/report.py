"""Generate the self-contained Russian Mosaic XXII report from numeric receipts."""
import argparse
from collections import Counter, defaultdict
from html import escape
import hashlib
from itertools import product
import json
from math import ceil, exp, log
from pathlib import Path
import random
from statistics import mean, median

CONTEXTS = (256, 2048, 8192)


def percent(values, p):
    data = sorted(values)
    position = (len(data) - 1) * p
    a = int(position)
    b = min(a + 1, len(data) - 1)
    return data[a] + (data[b] - data[a]) * (position - a)


def read_receipts(root):
    for path in sorted(root.rglob("*.json")):
        try:
            raw = path.read_bytes()
            data = json.loads(raw)
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            yield path.relative_to(root).as_posix(), data, hashlib.sha256(raw).hexdigest()


def summarize_pair(row):
    target = row["reference"]
    if min(row["decoded_tokens"], target["decoded_tokens"]) <= 0:
        return None
    target_tps = target["decoded_tokens"] / target["decode_s"]
    candidate_tps = row["decoded_tokens"] / row["decode_s"]
    iteration_cost = row["decode_s"] / len(row["iterator_s"])
    p = row["proposed"]
    return {
        "target_tps": target_tps, "candidate_tps": candidate_tps,
        "change": candidate_tps / target_tps - 1, "token_match": row["token_match"],
        "target_ttft": target["ttft_s"], "candidate_ttft": row["ttft_s"],
        "target_p95_step": percent(target["step_s"], .95), "candidate_p95_step": percent(row["step_s"], .95),
        "accepted": row["accepted"], "proposed": p,
        "acceptance": row["accepted"] / p if p else None,
        "draft_s": row["draft_s"], "fork_s": row["fork_s"], "verify_s": row["verify_s"],
        "rollback_s": row["rollback_s"], "required_emissions_per_iter": iteration_cost * target_tps,
        "candidate_peak_allocated": row["peak_allocated_bytes"],
    }


def confirm(records, expected_sources=()):
    """Only matched complete ABBA quadruplets at all three contexts contribute."""
    slots = defaultdict(list)
    for row in records:
        required = {"source", "context", "slot", "arm", "input_sha256", "stop", "token_match",
                    "output_token_sha256", "decoded_tokens", "decode_s", "ttft_s"}
        if required <= row.keys() and row.get("confirm") is True:
            slots[(row["source"], row["context"])].append(row)

    pairs = defaultdict(dict)
    bad = []
    for (source, context), rows in sorted(slots.items()):
        rows.sort(key=lambda r: r["slot"])
        arms = [r["arm"] for r in rows]
        expected = ["target", "candidate", "candidate", "target"]
        if int(source[1:]) % 2 == 0:
            expected = ["candidate" if side == "target" else "target" for side in expected]
        if (arms != expected or [r["slot"] for r in rows] != [1, 2, 3, 4]
                or {r["stop"] for r in rows} != {"fixed"}
                or {r["decoded_tokens"] for r in rows} != {128}
                or not all(r["token_match"] for r in rows)
                or len({r["input_sha256"] for r in rows}) != 1
                or len({r["output_token_sha256"] for r in rows}) != 1):
            bad.append(f"{source}/{context}")
            continue
        ttft = defaultdict(list)
        for row in rows:
            ttft[row["arm"]].append(row["ttft_s"])
        arms_time = {
            arm: [r["decode_s"] for r in rows if r["arm"] == arm] for arm in ("target", "candidate")
        }
        pairs[source][context] = (
            median([log(a / b) for a, b in zip(arms_time["target"], arms_time["candidate"], strict=True)]),
            ttft,
        )

    ready = {k:v for k,v in pairs.items() if set(v) == set(CONTEXTS)}
    if len(ready) < 6 or not expected_sources or set(ready) != set(expected_sources):
        return {"sources": len(ready), "bad": bad, "status": "данных мало"}
    keys = sorted(ready)
    source_log_gains = [sum(ready[key][c][0] for c in CONTEXTS) / len(CONTEXTS) for key in keys]
    weight = len(keys)
    estimate = exp(sum(source_log_gains) / weight) - 1
    randomizer = random.Random(220222)
    trials = [
        exp(sum(randomizer.choices(source_log_gains, k=weight)) / weight) - 1
        for _ in range(10000)
    ]
    ci = [percent(trials, p) for p in (0.025, 0.975)]
    ttft = {}
    for context in CONTEXTS:
        arms = {
            arm: [value for pair in ready.values() for value in pair[context][1][arm]]
            for arm in ("target", "candidate")
        }
        ttft[context] = {
            percentile: percent(arms["candidate"], percentile) / percent(arms["target"], percentile)
            for percentile in (0.50, 0.95)
        }

    # The decode result is valid only when independent EOS-aware QA parity exists.
    eos = [row for row in records if row.get("confirm_eos") is True]
    eos_ok = bool(eos) and all(row.get("token_match") is True for row in eos)
    ttft_ok = all(value <= 1.05 for summaries in ttft.values() for value in summaries.values())
    if not eos_ok or bad:
        status = "данных мало"
    elif estimate >= .1 and ci[0] > 0 and ttft_ok:
        status = "доказано"
    else:
        status = "не подтверждено"
    return dict(sources=weight, bad=bad, estimate=estimate, ci=ci, ttft_ratios=ttft, eos=eos_ok, status=status)


def nll_pairs(sides):
    contrasts = (
        ("q4_0_shared", "q4_0_selected"), ("q4_0_private", "q4_0_selected"),
        ("q4_0_shared", "q4_0_private"), ("q4_0_shared", "mixed_q4_q5_equal_bytes"),
        ("q4_0_pruning_control", "q4_0_selected"),
    )
    for candidate, reference in contrasts:
        if candidate not in sides or reference not in sides:
            continue
        data = list(zip(sides[candidate], sides[reference], strict=True))
        if not data or any(a["tokens"] != b["tokens"] or a["tokens"] <= 0 for a, b in data):
            raise ValueError("Различаются связанные позиции NLL")
        deltas = [(a["nll_sum"] - b["nll_sum"]) / a["tokens"] for a, b in data]
        if len(deltas) <= 5:
            draws = [mean(values) for values in product(deltas, repeat=len(deltas))]
        else:
            rng = random.Random(220222)
            draws = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(10000)]
        ordered = sorted(draws)
        empirical = [ordered[ceil(p * len(ordered)) - 1] for p in (0.025, 0.975)]
        linear = [percent(ordered, p) for p in (0.025, 0.975)]
        yield candidate, reference, len(data), fmt(mean(deltas), 6), *(fmt(value, 6) for value in empirical + linear)


def table(headers, rows, empty="Нет измерений"):
    head = "".join(f"<th scope='col'>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    if not body:
        body = f"<tr><td colspan='{len(headers)}'>{escape(empty)}</td></tr>"
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def fmt(number, digits=3):
    return "—" if number is None else f"{number:.{digits}f}"


def itemize(rows):
    return "".join(f"<li>{escape(text)}</li>" for text in rows)


def quality_rows(records):
    generations = defaultdict(list)
    nll = defaultdict(dict)
    for row in records:
        measurement = row.get("measurement")
        if measurement == "open_quality_generation" and row.get("case_mode") == "pilot":
            generations[(row["model_arm"], row["domain"])].append(row)
        if (row.get("case_mode") == "nll"
                and measurement in {"prompt_tail_nll", "fixed_reference_answer_nll"}):
            identity = (row["case_id"], row["input_sha256"], row["target_token_sha256"], measurement)
            nll[identity][row["model_arm"]] = row
    counts = []
    for (arm, domain), rows in sorted(generations.items()):
        stopped = Counter(row["stop"] for row in rows)
        finished = [row for row in rows if row["stop"] in {"eos", "token_limit"}]
        counts.append((arm, domain, len(rows), stopped["eos"], stopped["token_limit"], stopped["timeout"],
                       fmt(median([row["tokens"] for row in finished]) if finished else None, 1),
                       fmt(median([row["ttft_s"] for row in finished]) if finished else None),
                       fmt(median([row["model_elapsed_s"] for row in finished]) if finished else None)))
    contrasts = []
    for identity, arms in sorted(nll.items()):
        if set(arms) != {"shared2001", "dp6"}:
            continue
        shared, dp6 = arms["shared2001"], arms["dp6"]
        if shared["tokens"] != dp6["tokens"] or shared["tokens"] <= 0:
            raise ValueError("Различается число проверяемых токенов NLL")
        count = shared["tokens"]
        contrasts.append((identity[0], identity[3], count, fmt(dp6["nll_sum"] / count, 6),
                          fmt(shared["nll_sum"] / count, 6), fmt((shared["nll_sum"] - dp6["nll_sum"]) / count, 6)))
    return counts, contrasts


def html(protocol_sha, records, hashes, terminal, notes, expected_sources, profiles, scored_quality=None, b_short=None, offline_proposals=None):
    h1 = confirm(records, expected_sources)
    pairs = []
    chart = []
    oracle = []
    fp8_layer = []
    cache_diagnostics = []
    external = []
    e02_layers = defaultdict(list)
    nll = []
    nll_contrasts = []
    smoke = Counter()
    training = []
    for row in records:
        case = row.get("case_id", "—")
        if row.get("profile") == "one_l0_teacher_forced_no_logits" and "trial_forward_s" in row:
            trial = row["trial_forward_s"]
            duration = {name: median(values) for name, values in trial.items()}
            fp8_layer.append((
                case, row["tokens"], fmt(row["host_materialize_s"]), fmt(row["h2d_s"]),
                fmt(row["fp8_decode_and_place_s"]), fmt(row["single_load_s"]), fmt(row["warmup_s"]),
                fmt(duration["b1"]), fmt(duration["b4"]),
                f"{row['comparisons_passed']}/{row['comparisons_required']}",
                "да" if row["repeat_b1_exact"] else "нет", row["peak_cuda_allocated_bytes"],
            ))
        if row.get("boundary_diagnostic_only", False):
            for check in row.get("boundary_checks", []):
                fields = check["cache_fields"]
                cache_diagnostics.append((
                    case, check["forced_rejection_after"],
                    check["matching_continuation"] == check["clean_continuation"],
                    fmt(fields.get("ple_conv", {}).get("max_abs_float_delta"), 6),
                    fmt(fields.get("recurrent_states", {}).get("max_abs_float_delta"), 6),
                    fmt(fields.get("keys", {}).get("max_abs_float_delta"), 6),
                    fmt(max(check["logit_linf"], default=None), 6), "—",
                ))
        if row.get("arm") == "forced_native_reject" and row.get("real_eos_verified"):
            cache_diagnostics.append((
                case, "—", row["token_match"], "—", "—", "—", "—",
                row["terminal_eos_id"],
            ))
        if ("reference" in row and not row.get("boundary_diagnostic_only", False)
                and row.get("arm") != "forced_native_reject"):
            result = summarize_pair(row)
            if result is not None:
                if row.get("oracle_verification_only"):
                    feasible = (
                        row["token_match"] is True and row["accepted"] == row["proposed"] > 0
                        and row["stop"] == "fixed"
                    )
                    iterations = len(row["iterator_s"])
                    slack = (
                        (row["decoded_tokens"] / (1.10 * result["target_tps"]) - row["decode_s"]) / iterations
                        if feasible else None
                    )
                    oracle.append((case, row["accepted"], row["proposed"], row["token_match"],
                                   fmt(result["target_tps"]), fmt(result["candidate_tps"]) if feasible else "—",
                                   fmt(row["verify_s"]), fmt(slack)))
                    continue
                maximum = max(result["target_tps"], result["candidate_tps"])
                changed = "да" if result["token_match"] else "нет"
                rows = (("J30", result["target_tps"], "base"), ("кандидат", result["candidate_tps"], "candidate"))
                bars = "".join(f"<div class='bar'><span>{label}</span><b class='{style}' "
                               f"style='width:{max(1, 100*value/maximum):.2f}%'></b><span>{value:.2f}</span></div>"
                               for label, value, style in rows)
                chart.append(f"<figure><figcaption>{escape(case)}, токенов/с</figcaption>{bars}</figure>")
                pairs.append((case, fmt(result["target_tps"]), fmt(result["candidate_tps"]),
                              f"{result['change']:+.1%}", changed, fmt(result["acceptance"]),
                              fmt(result["target_ttft"]), fmt(result["candidate_ttft"]),
                              fmt(result["candidate_p95_step"]), fmt(result["draft_s"]),
                              fmt(result["fork_s"]), fmt(result["verify_s"]), fmt(result["rollback_s"]),
                              fmt(result["required_emissions_per_iter"])))
        for local in row.get("local", []):
            ev = local.get("eval_weighted_nmse") or {}
            external.append((local["layer"], str(local["experts"]), str(local.get("eval_routed", [])),
                             fmt(ev.get("q4_0"), 5), fmt(ev.get("shared"), 5), fmt(ev.get("private"), 5),
                             fmt(ev.get("q4_0_pruned"), 5), fmt(ev.get("equal_bytes"), 5),
                             local["repair_bytes"]["shared"],
                             fmt(local.get("eval_shared_recovered_fraction"), 4)))
        if "layer" in row and "scores" in row and "q4_0_layer" in row["scores"]:
            package, _ = case.split("/", 1)
            e02_layers[row["layer"], package].append(row)
        sides = row.get("network", {})
        nll_contrasts.extend(nll_pairs(sides))
        for arm, scores in sides.items():
            tokens = sum(s["tokens"] for s in scores)
            nll.append((arm, len(scores), tokens, fmt(sum(s["nll_sum"] for s in scores) / tokens, 6),
                        fmt(sum(s["elapsed_s"] for s in scores))))
        if row.get("stage") in {"dev", "tasks_dev"} and "observed" in row:
            smoke[(row["observed"]["model"], row["stage"], row.get("token_match"))] += 1
        for arm, data in row.get("trained", {}).items():
            training.append((arm, data["selected_step"], data["updates"], data["connector_parameters"],
                             data["connector_bytes"], data["copied_bank_bytes"], data["checkpoint_sha256"]))
    h1_note = f"{h1['status'].capitalize()}. Полных источников ABBA {h1['sources']}."
    if "estimate" in h1:
        h1_note += f" Парный эффект {h1['estimate']:+.2%}, 95% ДИ от {h1['ci'][0]:+.2%} до {h1['ci'][1]:+.2%}."
    html_head = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Neural Mosaic XXII</title>
<style>
:root{color-scheme:light;--text:#142338;--muted:#435166;--line:#c5d0dc;--paper:#f5f8fc;--accent:#0f4e76}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--text);font:16px/1.55 system-ui,sans-serif}
main{max-width:1220px;margin:auto;padding:2.5rem 1.5rem 6rem}
header{border-bottom:1px solid var(--line);padding-bottom:1.75rem}h1{font-size:clamp(2rem,4vw,3.8rem);line-height:1.12;margin:.2rem 0 1rem}
h2{font-size:1.5rem;margin:2.3rem 0 .6rem}h3{margin:1.65rem 0 .5rem}p{max-width:78ch}.muted{color:var(--muted)}
.table{overflow:auto;background:white;border:1px solid var(--line);border-radius:.5rem}table{border-collapse:collapse;min-width:100%;text-align:left}
td,th{padding:.52rem .7rem;border-bottom:1px solid #dfe7ef;vertical-align:top}th{background:#e8eff7;white-space:nowrap}td:last-child{overflow-wrap:anywhere}tbody tr:last-child td{border-bottom:0}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem;padding:1.15rem;background:#e8eff7;border-radius:.5rem;margin:1.2rem 0}
.flow b{padding:.5rem .65rem;background:white;border:1px solid var(--line);border-radius:.35rem}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(16rem,1fr));gap:1rem}figure{padding:.9rem;margin:0;background:white;border:1px solid var(--line);border-radius:.5rem}
figcaption{font-weight:600;overflow-wrap:anywhere}.bar{display:grid;grid-template-columns:5rem minmax(0,1fr) 3.2rem;align-items:center;gap:.5rem;margin:.5rem 0}
.bar b{height:.75rem;min-width:2px}.base{background:#607e9c}.candidate{background:#12746b}
code{overflow-wrap:anywhere}li{margin:.35rem 0}
</style></head><body><main>
<header><h1>Neural Mosaic XXII</h1><p>Инференс Qwen4 и независимая проверка поправок к квантизации</p></header>
"""
    opening = (
        f"<section><h2>Основной результат H1</h2><p>{escape(h1_note)}</p>"
        "<p>Критерий предусматривает прирост фиксированного B1 decode от 10%, "
        "положительную нижнюю границу 95% ДИ, TTFT в допуске 5% по p50 и p95 "
        "при каждом контексте и полное совпадение greedy с EOS. "
        "Шаги EOS и время до готового ответа измеряются отдельно.</p>"
        f"<p class='muted'>Протокол SHA256 <code>{escape(protocol_sha)}</code></p></section>"
    )
    generation_rows, quality_nll = quality_rows(records)
    quality_scores = []
    if scored_quality:
        normalized = [{
            "measurement": "open_quality_generation", "case_mode": "pilot", "model_arm": row["arm"],
            "domain": row["case_id"].split("-")[1], "stop": row["stop"], "tokens": row["tokens"],
            "ttft_s": row.get("ttft_s"), "model_elapsed_s": row.get("response_s"),
        } for row in scored_quality["rows"] if row["completed"] or row["stop"] == "timeout"]
        generation_rows, _ = quality_rows(normalized)
        for domain, result in scored_quality["domains"].items():
            for arm in ("dp6", "shared2001"):
                block = result[arm]
                scores = block["scores_on_finished"]
                quality_scores.append((domain, arm, block["planned"], block["finished"], scores["strict"],
                                       scores["format"], scores["extracted"], len(block["missing"])))
    quality_section = (
        "<section><h2>Открытые прикладные ответы Q</h2>"
        "<p>Квитанции генерации фиксируют завершение и время отдельно от оценки корректности. "
        "NLL рассчитан на одинаковых токенах у DP6 и J30.</p>"
        + table(("Модель", "Домен", "Запросы", "EOS", "Лимит", "Таймауты", "Медиана токенов",
                 "Медиана TTFT, с", "Медиана времени модели, с"), generation_rows)
        + "<h3>Независимая оценка открытого пилота</h3>"
        "<p>Короткие проверки исключены. На три семьи в каждом домене приходится мало "
        "наблюдений для общего вывода. Строгий критерий включает содержание и формат.</p>"
        + table(("Домен", "Модель", "План", "Завершено", "Строгий", "Формат", "Извлечено", "Пропуски"), quality_scores)
        + "<h3>Отдельные пары NLL</h3>"
        + table(("Запрос", "Токены оценки", "Число", "DP6 NLL/токен", "J30 NLL/токен", "Δ J30 − DP6"), quality_nll)
        + "</section>"
    )
    b_short_rows = []
    for case, row in (b_short or {}).items():
        divergence = row["first_divergence"]
        mismatch = (f"#{divergence['index_zero_based']}: {divergence['expected'][0]} → {divergence['observed'][0]}"
                    if divergence else "—")
        lift = row["short_decode_relative"]
        b_short_rows.append((case, f"{row['observed_runs']}/4", row["missing_runs"], row["tokens_per_run"],
                             "да" if row["parity"] else "нет", mismatch,
                             f"{lift:+.2%}" if lift is not None else "—"))
    profiles_section = (
        "<section><h2>Профилирование и batching A</h2>"
        "<p>Короткие замеры рассматриваются по профилям и по совпадению токенов. "
        "Времена CUDA-операций и запусков с CPU относятся к разным шкалам измерения.</p>"
        + table(("Серия", "Профиль", "Контекст", "Режим", "Токенов/с", "p95 шага, мс",
                 "Токены совпали", "Энергия с prefill, Дж"), profiles)
        + "<h3>Один слой из FP8 с общими весами</h3>"
        "<p>B1 последовательно выполняет четыре независимых форварда, B4 обрабатывает их группой. "
        "У обоих режимов одна загрузка. Во время чтения учитывается материализация в памяти CPU. "
        "Вычисление слоя выполняется после раскрытия FP8 в BF16.</p>"
        + table(("Пакет", "Позиции", "Чтение и staging, с", "H2D, с", "Раскрытие, с",
                 "Загрузка, с", "Прогрев, с", "B1, с", "B4, с", "Числа в допуске",
                 "Точный повтор B1", "Пик CUDA, байт"), fp8_layer)
        + "<h3>B-CONF-01 fused-only</h3>"
        "<p>Короткие блоки P01 имеют один источник и не дают доверительного интервала. "
        "Серия остановлена после изменения greedy ID при 8192 токенах. "
        "Подтверждающая панель осталась запечатана.</p>"
        + table(("Профиль", "Прогоны", "Пропуски", "ID за прогон", "Parity", "Первое расхождение",
                 "Прирост decode"), b_short_rows)
        + "</section>"
    )
    offline_rows = []
    if offline_proposals:
        for arm, runs in offline_proposals["p01"].items():
            stats = runs["full_k2"]
            offline_rows.append(("P01", arm, stats["decision_count"], stats["offered_decisions"],
                                 stats["first_token_matches"], stats["no_proposal_decisions"],
                                 fmt(stats["mean_match_length_per_decision"])))
        stats = offline_proposals["p02_suffix"]["full_k2"]
        offline_rows.append(("P02", "suffix", stats["decision_count"], stats["offered_decisions"],
                             stats["first_token_matches"], stats["no_proposal_decisions"],
                                 fmt(stats["mean_match_length_per_decision"])))
    draft = (
        "<section><h2>Композиционный граф D</h2>"
        "<div class='flow' aria-label='Граф исполнения D'>"
        "<b>Скрытое состояние J30 + embedding токена</b><span aria-hidden='true'>→</span>"
        "<b>Обучаемая проекция</b><span aria-hidden='true'>→</span>"
        "<b>Банки J30 L0 и L24</b><span aria-hidden='true'>→</span>"
        "<b>Строки замороженной LM head</b><span aria-hidden='true'>→</span>"
        "<b>Блочный verify J30</b><span aria-hidden='true'>→</span>"
        "<b>Принятие или откат KV, recurrent и PLE</b></div>"
        "<p>Граф обращается к исходным буферам G/U/D J30. Обучение меняет соединитель и коэффициенты. "
        "При отклонении суффикса сохраняется состояние принятого префикса и восстанавливается состояние "
        "при помощи короткого повторного форварда сохранённого префикса.</p>"
        + table(("Вариант", "Выбранный шаг", "Шагов обучения", "Параметров", "Байты соединителя",
                 "Байты копии", "SHA контрольной точки"), training)
        + "<h3>Открытые парные пробы B/C/D</h3>"
        + table(("Пара", "J30 ток/с", "Кандидат ток/с", "Разница", "Токены совпали",
                 "Доля принятия", "TTFT J30, с", "TTFT кандидата, с", "p95 шага кандидата, с",
                 "Draft, с", "Копия cache, с", "Verify, с", "Откат, с", "Токенов за итерацию для окупаемости"), pairs)
        + ("<div class='charts'>" + "".join(chart) + "</div>" if chart else "")
        + "<h3>Oracle для блочной проверки C</h3>"
        + table(("Пара", "Принято", "Предложено", "Токены совпали", "J30 ток/с",
                 "Верхняя оценка ток/с", "Verify, с", "Остаток бюджета для +10%, с/итерацию"), oracle)
        + "<h3>Предложения на сохранённых последовательных траекториях</h3>"
        "<p>Кандидаты сравниваются при k=2 только на общих позициях P01. P02 доступен для suffix. "
        "Все шаги одного источника зависимы. Для shared и no-bank совпадения восстановлены косвенно. "
        "Во всех отражённых решениях этих двух ветвей первый предложенный ID был отвергнут, "
        "а выданный первый ID блочной проверки совпал с последовательным B1. "
        "Однотокенный replay повторил это решение. Расхождение в отдельной ветви verifier "
        "на позиции 8 не переносится на эти сохранённые ветви. Для остальных позиций и "
        "источников совместимый learned draft остаётся неизвестным. "
        "На P02 из 14 полных позиций suffix предложил токены в 13 и совпал по первому ID в 12. "
        "При условии непустого предложения доля составляет 12/13.</p>"
        + table(("Источник", "Draft", "Позиции", "Непустых предложений", "Совпал первый ID",
                 "Без предложения", "Средняя длина совпавшего префикса"), offline_rows)
        + "<h3>Диагностика состояния D-02</h3>"
        "<p>Парные сравнения с последовательным B1 объединяют погрешность блочного forward "
        "и эффект crop. В таблице приведены максимальные абсолютные дельты. "
        "Отдельный открытый EOS-кейс проверяет факт остановки. "
        "Измерения скорости D-02 приостановлены.</p>"
        + table(("Случай", "Принято до отказа", "Следующие ID совпали", "PLE conv", "Recurrent",
                 "Ключи", "Логиты", "Фактический EOS"), cache_diagnostics)
        + "</section>"
    )
    e02 = []
    for (layer, package), cases in sorted(e02_layers.items()):
        members = {case["case_id"] for case in cases}
        if len(members) != len(cases):
            raise ValueError(f"Дублированный источник E-02 в {package}")
        for arm in sorted(cases[0]["scores"]):
            trial_scores = [case["scores"][arm] for case in cases]
            controls = [case["scores"]["q4_0_layer"] for case in cases]
            if any(a["tokens"] != b["tokens"] or a["tokens"] <= 0
                   for a, b in zip(trial_scores, controls, strict=True)):
                raise ValueError(f"Непарные позиции E-02 в {package}")
            effect = mean((a["nll_sum"] - b["nll_sum"]) / a["tokens"]
                          for a, b in zip(trial_scores, controls, strict=True))
            local = [case.get("nmse", {}).get(arm) for case in cases]
            e02.append((layer, package, arm, len(cases), sum(a["tokens"] for a in trial_scores),
                        fmt(mean(local), 6) if all(x is not None for x in local) else "—", fmt(effect, 6)))
    ext = (
        "<section><h2>Внешняя квантизация E</h2>"
        "<p>Q4_0 и Q5_0 берутся из пакета GGUF 0.19.0. Сквозная замена касается выбранных экспертов "
        "трёх слоёв. Скорость этой реализации с распакованными матрицами относится к PyTorch. "
        "Отдельный системный тест требует опубликованную GGUF и llama.cpp.</p>"
        + table(("Слой", "Эксперты", "Маршруты в оценке", "Q4_0 NMSE", "Shared NMSE", "Private NMSE",
                 "Pruning NMSE", "Равные байты NMSE", "Байты поправки", "Доля устранённой ошибки shared"), external)
        + "<h3>Парный NLL после сквозной подстановки</h3>"
        + table(("Режим", "Входы", "Токены", "NLL на токен", "Сумма времени, с"), nll)
        + "<p>Парные разности усреднены по источникам. Для трёх источников интервал получен из "
          "всех 27 упорядоченных bootstrap-выборок. В качестве основной приведена исходная эмпирическая оценка E-LOCAL-01, затем линейная проверка чувствительности.</p>"
        + table(("Кандидат", "Контроль", "Источники", "Δ NLL", "95% ДИ, нижняя", "95% ДИ, верхняя", "Линейная нижняя", "Линейная верхняя"), nll_contrasts)
        + "<h3>E-02 с полным экспертным слоем</h3>"
        "<p>Каждый слой подставляется отдельно в замороженную сеть. "
        "Открытые short и pilot показаны по пакетам. Пилот L0 содержит по одному источнику на страту "
        "и не даёт независимой оценки разброса внутри страт.</p>"
        + table(("Слой", "Пакет", "Подстановка", "Источники", "Токены", "Локальный NMSE",
                 "Δ NLL против чистого Q4_0"), e02)
        + "</section>"
    )
    end = (
        "<section><h2>Проверка и воспроизводимость</h2>"
        + table(("Модель", "Проверка XXI", "Совпадение", "Строк"), [(*k, count) for k, count in sorted(smoke.items())])
        + "<h3>Состояние пакетов</h3>"
        + table(("Пакет", "Статус", "Пропуски", "Причина"), terminal)
        + ("<h3>Границы наблюдений</h3><ul>" + itemize(notes) + "</ul>" if notes else "")
        + "<h3>Хеши использованных квитанций</h3>" + table(("Файл", "SHA256"), hashes)
        + "</section></main></body></html>"
    )
    return html_head + opening + profiles_section + draft + ext + quality_section + end + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("mosaic22/results"))
    parser.add_argument("--protocol", type=Path, default=Path("mosaic22/protocol.json"))
    parser.add_argument("--out", type=Path, default=Path("mosaic22/REPORT-MOSAIC-22.html"))
    parser.add_argument("--notes", type=Path, default=Path("mosaic22/report-notes.json"))
    parser.add_argument("--confirm-binding", type=Path)
    parser.add_argument("--quality-audit", type=Path, default=Path("mosaic22/audit/Q-open-scored.json"))
    parser.add_argument("--b-short-audit", type=Path, default=Path("mosaic22/audit/B-short.json"))
    parser.add_argument("--q-nll", type=Path, default=Path("mosaic22/q_open/nll-numeric-open.json"))
    parser.add_argument("--offline-proposals", type=Path, default=Path("mosaic22/c_spec/offline-proposals-result.json"))
    args = parser.parse_args()
    protocol_sha = hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    records, hashes, terminal, profiles = [], [], [], []
    scored_quality = None
    for relative, obj, sha in read_receipts(args.results):
        if "row" in obj and "plan_sha256" in obj:
            records.append(obj["row"])
        elif relative.endswith("terminal.json"):
            terminal.append((obj.get("package_id", relative), obj.get("status", "—"),
                             len(obj.get("missing", [])), obj.get("reason", "—")))
        elif relative.endswith("Q-open-scored.json") and {"domains", "packages", "rows"} <= obj.keys():
            if scored_quality is not None:
                raise ValueError("Повторная сводка независимой оценки Q")
            scored_quality = obj
        elif relative.endswith("summary.json") and isinstance(obj.get("arms"), dict):
            for label, arm in obj["arms"].items():
                for trial in arm.get("trials", []):
                    profiles.append((obj.get("id", relative), label, arm.get("context", "—"),
                                     trial["arm"], fmt(trial.get("effective_tps")),
                                     str([round(x, 2) for x in trial.get("p95_device_step_ms", [])]),
                                     arm.get("token_match", "—"), fmt(trial.get("energy_j_including_prefill"))))
        else:
            continue
        hashes.append((relative, sha))
    if args.quality_audit.is_file() and scored_quality is None:
        raw = args.quality_audit.read_bytes()
        scored_quality = json.loads(raw)
        hashes.append(("audit/Q-open-scored.json", hashlib.sha256(raw).hexdigest()))
    b_short = None
    if args.b_short_audit.is_file():
        raw = args.b_short_audit.read_bytes()
        b_short = json.loads(raw)
        hashes.append(("audit/B-short.json", hashlib.sha256(raw).hexdigest()))
    if args.q_nll.is_file():
        raw = args.q_nll.read_bytes()
        numeric = json.loads(raw)
        for profile in numeric["profiles"]:
            for row in profile["scores"]:
                records.append({**row, "case_mode": "nll", "model_arm": profile["arm"],
                                "measurement": "fixed_reference_answer_nll"})
        hashes.append(("q_open/nll-numeric-open.json", hashlib.sha256(raw).hexdigest()))
    offline_proposals = None
    if args.offline_proposals.is_file():
        raw = args.offline_proposals.read_bytes()
        offline_proposals = json.loads(raw)
        hashes.append(("c_spec/offline-proposals-result.json", hashlib.sha256(raw).hexdigest()))
    notes = json.loads(args.notes.read_bytes()) if args.notes.is_file() else []
    expected_sources = ()
    if args.confirm_binding is not None:
        raw = args.confirm_binding.read_bytes()
        binding = json.loads(raw)
        if binding["protocol_sha256"] != protocol_sha or binding["status"] != "M":
            raise ValueError("Invalid locked confirmation binding")
        expected_sources = binding["ordered_speed_sources"]
        hashes.append((args.confirm_binding.name, hashlib.sha256(raw).hexdigest()))
    output = html(protocol_sha, records, hashes, terminal, notes, expected_sources, profiles, scored_quality, b_short, offline_proposals)
    args.out.write_text(output, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
