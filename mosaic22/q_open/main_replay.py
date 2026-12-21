"""Recalculate the matched held-out Q panel from signed receipts and independent numeric grades."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np

from mosaic22.model.runtime import token_sha
from mosaic22.q_open.main_admission import read, require, wall
from mosaic22.q_open.main_plan import CAPS, DOMAINS, EOS, FAMILIES, PROTOCOL_SHA, schedule


METRICS = ("strict", "content", "format", "extracted")


def family_ids(domain):
    return [f"sealed-{domain}-{i:02d}" for i in range(1, FAMILIES + 1)]


def collect(terminal_path, plan_path, phase, graded):
    terminal, terminal_sha = read(terminal_path)
    manifest, plan_sha = read(plan_path, terminal["plan_sha256"])
    arm, domain = manifest["q_model_arm"], manifest["q_domain"]
    nll = phase == "reference_nll"
    expected_package = f"Q-main-{'nll' if nll else 'generation'}-{arm}-{domain}"
    require(manifest["q_phase"] == phase and manifest["stage"] == terminal["stage"] == "main"
            and manifest["package_id"] == terminal["package_id"] == expected_package
            and manifest["protocol_sha256"] == terminal["protocol_sha256"] == PROTOCOL_SHA
            and manifest["profile_sha256"] == terminal["profile_sha256"]
            and manifest["timeout_s"] == terminal["timeout_s"] == 180
            and terminal["status"] in {"complete", "stopped"} and manifest["require_match"] is False
            and manifest.get("reference_nll", False) is nll, "Receipt is not the fixed Q main profile")
    tasks = manifest["tasks"]
    require([task["case_id"] for task in tasks] == family_ids(domain)
            and all(task["model_arm"] == arm and task["domain"] == domain and task["phase"] == phase
                    and task["open"] is False and task["cap"] == CAPS[domain]
                    and task["input_sha256"] == token_sha(task["input_ids"]) for task in tasks),
            "Wrong matched family order")
    digests = terminal["receipts"]
    require(len(digests) <= FAMILIES and terminal["missing"] == [task["case_id"] for task in tasks[len(digests):]],
            "Main receipt has an inconsistent missing census")
    grade_block = None
    if not nll:
        grade_block = graded["packages"][expected_package]
        require(grade_block["plan"] == plan_sha and grade_block["terminal"] == terminal_sha
                and grade_block["status"] == terminal["status"], "Independent grade did not bind the main generation")
    rows, timeouts = {}, []
    for i, (task, digest) in enumerate(zip(tasks, digests)):
        wrapper, _ = read(terminal_path.parent / f"case-{i:05d}.json", digest)
        row = wrapper["row"]
        name = task["case_id"]
        require(row["case_id"] == name and row["input_sha256"] == task["input_sha256"]
                and wrapper["plan_sha256"] == plan_sha, "Main Q input receipt changed")
        if row["stop"] == "timeout":
            timeouts.append(name)
            rows[name] = {"completed": False, "stop": "timeout"}
            continue
        require(row["model_arm"] == arm and row["domain"] == domain and row["input_token_match"] is True
                and wall(row) < 180, "Main Q elapsed or generation identity failed")
        if nll:
            ids = task["target_ids"]
            expected_target = token_sha(ids)
            require(row["stop"] == "fixed" and row["case_mode"] == "nll"
                    and row["measurement"] == "fixed_reference_answer_nll"
                    and row["target_token_sha256"] == row["output_token_sha256"] == task["target_token_sha256"]
                    == expected_target and row["tokens"] == task["scored_tokens"] == len(ids)
                    and task["combined_sha256"] == row["combined_sha256"] == token_sha([*task["input_ids"], *ids])
                    and isfinite(row["nll_sum"]) and row["nll_sum"] >= 0, "Main NLL target token digest changed")
            rows[name] = {k: row[k] for k in ("input_sha256", "target_token_sha256", "combined_sha256", "tokens", "nll_sum", "elapsed_s")}
            rows[name].update(completed=True, stop="fixed")
        else:
            ids = row["output_ids"]
            grade = graded["by_case"][arm, name]
            require(row["case_mode"] == "main" and row["measurement"] == "confirmed_quality_generation"
                    and grade["receipt_sha256"] == digest and grade["completed"] is True and grade["stop"] == row["stop"]
                    and row["output_token_sha256"] == grade["output_token_sha256"] == token_sha(ids)
                    and len(ids) == grade["tokens"] == row["tokens"] and 0 < len(ids) <= CAPS[domain]
                    and not set(EOS).intersection(ids[:-1])
                    and (row["stop"] == "eos" and row["terminal_eos_id"] == ids[-1] and ids[-1] in EOS
                         or row["stop"] == "token_limit" and row["terminal_eos_id"] is None
                         and len(ids) == CAPS[domain] and ids[-1] not in EOS)
                    and type(grade["strict"]) is bool and type(grade["empty"]) is bool
                    and not (grade["strict"] and grade["empty"]), "Generation output cannot be matched to independent grade")
            rows[name] = {"completed": True, "stop": row["stop"], "tokens": len(ids), "ttft_s": row["ttft_s"],
                          "wall_s": wall(row), "response_s": row["model_elapsed_s"], "empty": grade["empty"],
                          **{k: grade[k] for k in METRICS if k in grade}}
    require(timeouts == terminal["timeouts"], "Timeout census changed")
    hashes = {task["case_id"]: task["input_sha256"] for task in tasks}
    return (arm, domain), (rows, hashes), {"terminal_sha256": terminal_sha, "plan_sha256": plan_sha,
                                         "status": terminal["status"], "missing": terminal["missing"]}


def interval(values_by_domain):
    if not values_by_domain or any(len(values) < 3 for values in values_by_domain):
        return None
    rng = np.random.default_rng(220225)
    samples = [np.mean(rng.choice(values, (10000, len(values)), replace=True), axis=1) for values in values_by_domain]
    return np.quantile(np.mean(samples, axis=0), [.025, .975], method="linear").tolist()


def recalculate(generations, nll_runs):
    domains = {}
    deltas_by_metric = {metric: [] for metric in METRICS}
    for domain in DOMAINS:
        base, base_ids = generations.get(("dp6", domain), ({}, {}))
        shared, shared_ids = generations.get(("shared2001", domain), ({}, {}))
        require(not (base_ids and shared_ids) or base_ids == shared_ids, "Inputs differ between J30 and DP6")
        matched = [name for name in family_ids(domain) if shared.get(name, {}).get("completed")
                   and base.get(name, {}).get("completed")]
        paired = {}
        for metric in METRICS:
            deltas = [int(shared[name][metric]) - int(base[name][metric]) for name in matched
                      if metric in shared[name] and metric in base[name]]
            deltas_by_metric[metric].append(deltas)
            paired[metric] = {"matched_pairs": len(deltas), "delta": mean(deltas) if deltas else None,
                              "ci95": interval([deltas])}
        population = {}
        for arm, rows in (("dp6", base), ("shared2001", shared)):
            finished = [row for row in rows.values() if row["completed"]]
            stops = Counter(row["stop"] for row in rows.values())
            strict = [row for row in finished if row["strict"]]
            population[arm] = {"planned": FAMILIES, "completed": len(finished), "strict_completed": len(strict),
                               "strict_operational_rate": len(strict) / FAMILIES,
                               "completed_only_strict_rate": len(strict) / len(finished) if finished else None,
                               "stops": dict(stops), "missing": FAMILIES - len(rows),
                               "empty": sum(r["empty"] for r in finished),
                               "p50_p95_ttft_s": np.quantile([r["ttft_s"] for r in finished], [.5, .95]).tolist() if finished else None,
                               "time_to_strict_answer_s": [row["response_s"] for row in strict],
                               "output_tokens": sum(row["tokens"] for row in finished)}
        a, a_inputs = nll_runs.get(("shared2001", domain), ({}, {}))
        b, b_inputs = nll_runs.get(("dp6", domain), ({}, {}))
        require((not (a_inputs and b_inputs) or a_inputs == b_inputs) and
                (not (a_inputs and shared_ids) or a_inputs == shared_ids)
                and (not (b_inputs and base_ids) or b_inputs == base_ids), "NLL and generation prompt IDs differ")
        nll_pairs = []
        for name in family_ids(domain):
            if a.get(name, {}).get("completed") and b.get(name, {}).get("completed"):
                left, right = a[name], b[name]
                require(all(left[k] == right[k] for k in ("input_sha256", "target_token_sha256", "combined_sha256", "tokens")),
                        "J30 and DP6 NLL targets differ")
                nll_pairs.append({"case_id": name, "tokens": left["tokens"], "shared_nll": left["nll_sum"], "dp6_nll": right["nll_sum"]})
        positions = sum(row["tokens"] for row in nll_pairs)
        domains[domain] = {"completed_matched_pairs": matched, "paired_content": paired,
                           "generation": population, "nll_pairs": nll_pairs, "paired_nll_tokens": positions,
                           "nll_delta_per_token": sum(r["shared_nll"] - r["dp6_nll"] for r in nll_pairs) / positions
                           if positions else None}
    macro = {metric: {"delta": mean(mean(p) for p in paired) if all(paired) else None,
                      "ci95": interval(paired)} for metric, paired in deltas_by_metric.items()}
    return {"domains": domains, "equal_weight_macro_completed_pairs": macro}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent-scored", type=Path, required=True)
    parser.add_argument("--independent-scored-sha256", required=True)
    parser.add_argument("--generation", action="append", nargs=2, type=Path, required=True, metavar=("TERMINAL", "PLAN"))
    parser.add_argument("--nll", action="append", nargs=2, type=Path, metavar=("TERMINAL", "PLAN"))
    args = parser.parse_args()
    graded, scored_sha = read(args.independent_scored, args.independent_scored_sha256)
    graded["by_case"] = {(row["arm"], row["case_id"]): row for row in graded["rows"]}
    require(len(graded["by_case"]) == len(graded["rows"]), "Duplicate independent grades")
    outputs, seals = {}, {}
    for phase, docs in (("generation", args.generation), ("reference_nll", args.nll or [])):
        results = {}
        for terminal, plan in docs:
            key, result, mini = collect(terminal, plan, phase, graded)
            require(key in schedule() and key not in results, "Unexpected or duplicate Q main arm")
            results[key] = result
            seals[f"{phase}-{key[0]}-{key[1]}"] = mini
        outputs[phase] = results
    result = recalculate(outputs["generation"], outputs["reference_nll"])
    print(json.dumps({**result, "independent_scored_sha256": scored_sha, "seals": seals}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
