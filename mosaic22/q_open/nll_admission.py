"""Reconcile the independent generation and fixed-reference NLL allocations."""
import argparse
import hashlib
import json
from math import isfinite
from pathlib import Path

from mosaic22.model.runtime import token_sha
from mosaic22.q_open.main_admission import SHA, power, read, require, wall


def summarize(terminal_path, plan_path, references, generation_lock, config):
    """Run on the operator's open evidence. Emit no input or reference token IDs."""
    terminal, terminal_sha = read(terminal_path)
    plan, plan_sha = read(plan_path, terminal["plan_sha256"])
    require(plan["stage"] == terminal["stage"] == "bounded" and terminal["status"] == "complete"
            and plan["mode"] == terminal["mode"] == "generation" and plan["require_match"] is terminal["require_match"] is False
            and not terminal["missing"] and not terminal["timeouts"] and plan["package_id"] == terminal["package_id"]
            and plan["protocol_sha256"] == terminal["protocol_sha256"] == generation_lock["base_protocol_sha256"]
            and plan["profile_sha256"] == terminal["profile_sha256"]
            and plan["startup_s"] == generation_lock["budget"]["per_generation_startup_cap_s"]
            and plan["timeout_s"] == terminal["timeout_s"] == generation_lock["budget"]["per_case_cap_s"],
            "Open NLL needs the audited bounded answer-only profile")
    tasks = plan["tasks"]
    require(len(tasks) == len(terminal["receipts"]) == generation_lock["budget"]["pilot_per_arm_domain"],
            "Open NLL needs three complete checked cases")
    arm, domain = tasks[0]["model_arm"], tasks[0]["domain"]
    require(arm in generation_lock["domain_arm_order"][domain]
            and plan["package_id"] == f"Q-open-{arm}-{domain}-nll-answer", "Unexpected reference NLL profile")
    case_ids = sorted(key for key in generation_lock["open_prompt_token_sha256"] if key.startswith(f"open-{domain}-"))
    require([task["case_id"] for task in tasks] == case_ids, "Open NLL family order changed")
    scores = []
    for i, (job, digest) in enumerate(zip(tasks, terminal["receipts"], strict=True)):
        receipt, row_sha = read(terminal_path.parent / f"case-{i:05d}.json", digest)
        row = receipt["row"]
        key = job["case_id"]
        reference = references[key]
        prompt, answer = job["input_ids"], job["answer_token_ids"]
        require(job["mode"] == row["case_mode"] == "nll" and row["measurement"] == "fixed_reference_answer_nll"
                and job["model_arm"] == row["model_arm"] == arm and job["domain"] == row["domain"] == domain
                and job["answer_tokens_sha256"] == config["open_reference_tokens_sha256"]
                and answer == reference["target_ids"] and all(tok not in generation_lock["eos_ids"] for tok in answer)
                and job["combined_sha256"] == reference["combined_sha256"] == token_sha([*prompt, *answer])
                and receipt["plan_sha256"] == plan_sha and key == row["case_id"]
                and job["input_sha256"] == row["input_sha256"] == reference["input_sha256"] == token_sha(prompt)
                == generation_lock["open_prompt_token_sha256"][key] and row["input_token_match"] is True
                and row["stop"] == "fixed" and job["scored_tokens"] == row["tokens"] == len(answer) > 0
                and job["target_token_sha256"] == row["target_token_sha256"] == row["output_token_sha256"]
                == reference["target_sha256"] == token_sha(answer)
                and isfinite(row["nll_sum"]) and row["nll_sum"] >= 0 and wall(row) < terminal["timeout_s"],
                "Open NLL is not an immutable score on the fixed answers")
        scores.append({"case_id": key, "input_sha256": row["input_sha256"], "target_token_sha256": row["target_token_sha256"],
                       "combined_sha256": reference["combined_sha256"], "tokens": len(answer),
                       "prefill_tokens": len(prompt) + len(answer), "wall_s": row["wall_s"], "elapsed_s": row["elapsed_s"],
                       "nll_sum": row["nll_sum"], "case_sha256": row_sha})
    require(plan["required_tokens"] == terminal["required_tokens"] == max(row["tokens"] for row in scores),
            "NLL limit differs from the frozen open targets")
    owner, owner_sha = read(terminal_path.parent / "owner.json")
    worker, worker_sha = read(terminal_path.parent / "worker.json")
    startup = worker["startup_wall_s"]
    require(owner["plan_sha256"] == plan_sha and isfinite(startup) and startup > 0, "Invalid NLL startup")
    return {"arm": arm, "domain": domain, "scores": scores, "startup_wall_s": startup,
            "startup_s": plan["startup_s"], "timeout_s": plan["timeout_s"], "worker_sha256": worker_sha,
            "owner_sha256": owner_sha, "terminal_sha256": terminal_sha, "plan_sha256": plan_sha}


def normalize_open(summary, binding, mirror, lock, config):
    """Join independently verified reference digests to the redacted operator mirror."""
    require(summary["stage"] == "nll" and not summary["short_counted_as_quality"]
            and binding["open_reference_tokens_sha256"] == config["open_reference_tokens_sha256"],
            "Expected the audited open answer-only measurements")
    result = []
    for name, run in sorted(summary["arms"].items()):
        arm, domain = name.split("-", 1)
        directory = mirror / name
        terminal, terminal_sha = read(directory / "terminal.json", run["terminal_sha256"])
        worker, worker_sha = read(directory / "worker.json")
        owner, owner_sha = read(directory / "owner.json")
        require(run["stage"] == terminal["stage"] == "bounded" and run["status"] == terminal["status"] == "complete"
                and not (terminal["missing"] or terminal["timeouts"] or run["missing"] or run["timeouts"])
                and terminal["mode"] == "generation" and terminal["require_match"] is False
                and terminal["package_id"] == f"Q-open-{name}-nll-answer"
                and terminal["timeout_s"] == lock["budget"]["per_case_cap_s"]
                and terminal["protocol_sha256"] == lock["base_protocol_sha256"]
                and terminal["plan_sha256"] == owner["plan_sha256"] == run["plan_sha256"]
                and terminal["receipts"] == [row["case_sha256"] for row in run["cases"]], "NLL receipt chain changed")
        score_rows = []
        for row in run["cases"]:
            ref = binding["cases"][row["case_id"]]
            require(row["stop"] == "fixed" and row["output_token_sha256"] == ref["target_sha256"]
                    and row["tokens"] == ref["target_tokens"], "Audited NLL targets differ from the operator summary")
            allowed = ("case_id", "input_sha256", "tokens", "wall_s", "elapsed_s", "nll_sum", "case_sha256")
            score_rows.append({**{key: row[key] for key in allowed}, "target_token_sha256": ref["target_sha256"],
                               "combined_sha256": ref["combined_sha256"], "prefill_tokens": ref["prefill_tokens"]})
        require(terminal["required_tokens"] == max(row["tokens"] for row in score_rows), "NLL terminal cap changed")
        result.append({"arm": arm, "domain": domain, "scores": score_rows,
                       "startup_wall_s": worker["startup_wall_s"], "startup_s": lock["budget"]["per_generation_startup_cap_s"],
                       "timeout_s": terminal["timeout_s"], "worker_sha256": worker_sha,
                       "owner_sha256": owner_sha, "terminal_sha256": terminal_sha, "plan_sha256": run["plan_sha256"]})
    return {"open_reference_tokens_sha256": binding["open_reference_tokens_sha256"], "profiles": result}


def verify_nll(summary, generation_lock, config):
    require(summary["open_reference_tokens_sha256"] == config["open_reference_tokens_sha256"],
            "Reference token commitment changed")
    profiles = {}
    matched_reference = {}
    for profile in summary["profiles"]:
        key = profile["arm"], profile["domain"]
        require(key not in profiles and key[0] in generation_lock["domain_arm_order"][key[1]],
                "Unexpected or duplicate NLL profile")
        require(all(SHA.fullmatch(profile[field]) for field in ("worker_sha256", "terminal_sha256",
                    "owner_sha256", "plan_sha256")), "Missing NLL evidence digest")
        startup_cap = generation_lock["budget"]["per_generation_startup_cap_s"]
        timeout = generation_lock["budget"]["per_case_cap_s"]
        observed = profile["startup_wall_s"]
        require(profile["startup_s"] == startup_cap and profile["timeout_s"] == timeout
                and isfinite(observed) and observed > 0, "NLL profile limits or time changed")
        rows = profile["scores"]
        expected = sorted(name for name in generation_lock["open_prompt_token_sha256"] if name.startswith(f"open-{key[1]}-"))
        require(len(expected) == generation_lock["budget"]["pilot_per_arm_domain"]
                and [row["case_id"] for row in rows] == expected, "Missing full open NLL references")
        for row in rows:
            case = row["case_id"]
            identity = (row["input_sha256"], row["target_token_sha256"], row["combined_sha256"],
                        row["tokens"], row["prefill_tokens"])
            require(identity[0] == generation_lock["open_prompt_token_sha256"][case]
                    and all(SHA.fullmatch(d) for d in identity[:3]) and SHA.fullmatch(row["case_sha256"])
                    and identity[4] > identity[3] > 0 and wall(row) < timeout and isfinite(row["nll_sum"])
                    and row["nll_sum"] >= 0, "Invalid source or score in redacted NLL evidence")
            require(matched_reference.setdefault(case, identity) == identity, "Open answer targets differ across arms")
        margin = config["time_margin"]
        case_reserve = margin * max(wall(row) for row in rows)
        startup_with_margin = margin * observed
        profiles[key] = {**profile, "guarded_case_s": case_reserve, "startup_with_margin_s": startup_with_margin,
                         "ready": case_reserve <= timeout and startup_with_margin <= startup_cap}
    require(set(profiles) == {(arm, domain) for domain, arms in generation_lock["domain_arm_order"].items()
                             for arm in arms}, "All six paired open NLL profiles are required")
    return profiles


def joint(generation, nll_profiles, generation_lock, config):
    require(generation["id"] == generation_lock["id"]
            and generation["admission_sha256"] == config["generation_admission_sha256"]
            and generation["separate_nll_reserve_s"] == config["nll_max_gpu_s"]
            and generation["exclusive_allocation_s"] <= config["authorized_total_gpu_s"],
            "Generation receipt not sized under the authorized split")
    require(generation["closed_request_commitment"] == generation_lock["sealed_requests_commitment_sha256"]
            and generation["closed_label_commitment"] == generation_lock["sealed_labels_commitment_sha256"],
            "Closed Q commitment changed")
    nll_viable = all(row["ready"] for row in nll_profiles.values())
    recovery = max(row["startup_s"] for row in nll_profiles.values())
    candidates = []
    for row in generation["candidates"]:
        n = row["families_per_domain"]
        gen_eta = row["eta_s"] - config["nll_max_gpu_s"] if row["eta_s"] is not None else None
        by_profile = {f"{arm}-{domain}": profile["startup_s"] + profile["timeout_s"] + (n - 1) * profile["guarded_case_s"]
                      for (arm, domain), profile in nll_profiles.items()}
        nll_eta = sum(by_profile.values()) + recovery
        fits = (nll_viable and gen_eta is not None and gen_eta <= config["generation_max_gpu_s"]
                and nll_eta <= config["nll_max_gpu_s"] and gen_eta + nll_eta <= generation["available_s"])
        candidates.append({"families_per_domain": n, "generation_eta_s": gen_eta,
                           "nll_eta_s": nll_eta, "nll_seconds_by_profile": by_profile, "fits": fits})
    chosen = max((row["families_per_domain"] for row in candidates if row["fits"]), default=0)
    gen_profiles = {(arm, domain): generation["profiles"][f"{arm}-{domain}"]
                    for domain, arms in generation_lock["domain_arm_order"].items() for arm in arms}
    return {"id": config["id"], "status": "eligible_pending_M" if chosen else "open_only",
            "implicit_authorization": False, "families_per_domain": chosen, "available_s": generation["available_s"],
            "generation_max_gpu_s": config["generation_max_gpu_s"], "nll_max_gpu_s": config["nll_max_gpu_s"],
            "nll_technical_startup_reserve_s": recovery, "candidates": candidates,
            "nll_profiles": {f"{arm}-{domain}": row for (arm, domain), row in nll_profiles.items()},
            "strict_quality_power": power(gen_profiles, chosen, generation_lock),
            "profiles_in_order": generation["profiles_in_order"], "data_release": generation["data_release"],
            "closed_request_commitment": generation["closed_request_commitment"],
            "closed_label_commitment": generation["closed_label_commitment"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--generation-lock", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    redact = commands.add_parser("summarize-open")
    redact.add_argument("--reference-tokens", required=True, type=Path)
    redact.add_argument("--profile", action="append", nargs=2, required=True, type=Path, metavar=("TERMINAL", "PLAN"))
    normalize = commands.add_parser("normalize-open")
    for option in ("operator-summary", "audit-binding", "open-mirror"):
        normalize.add_argument("--" + option, required=True, type=Path)
    for option in ("operator-summary-sha256", "audit-binding-sha256"):
        normalize.add_argument("--" + option, required=True)
    combine = commands.add_parser("joint")
    for option in ("generation-receipt", "open-nll-summary"):
        combine.add_argument("--" + option, required=True, type=Path)
        combine.add_argument("--" + option + "-sha256", required=True)
    args = parser.parse_args()
    config, lock_sha = read(args.admission)
    generation_lock, _ = read(args.generation_lock, config["generation_admission_sha256"])
    if args.action == "summarize-open":
        raw = args.reference_tokens.read_bytes()
        observed = hashlib.sha256(raw).hexdigest()
        require(observed == config["open_reference_tokens_sha256"], "Wrong audited open NLL reference fixture")
        lines = list(map(json.loads, raw.splitlines()))
        references = {row["case_id"]: row for row in lines}
        require(len(lines) == len(references) and references.keys() == generation_lock["open_prompt_token_sha256"].keys(),
                "Wrong open reference census")
        profiles = [summarize(t, p, references, generation_lock, config) for t, p in args.profile]
        result = {"open_reference_tokens_sha256": observed, "profiles": profiles}
        verify_nll(result, generation_lock, config)
    elif args.action == "normalize-open":
        summary, summary_sha = read(args.operator_summary, args.operator_summary_sha256)
        binding, audit_sha = read(args.audit_binding, args.audit_binding_sha256)
        result = normalize_open(summary, binding, args.open_mirror, generation_lock, config)
        verify_nll(result, generation_lock, config)
        result.update(operator_summary_sha256=summary_sha, audit_binding_sha256=audit_sha)
    else:
        generation, generation_sha = read(args.generation_receipt, args.generation_receipt_sha256)
        summary, nll_sha = read(args.open_nll_summary, args.open_nll_summary_sha256)
        profiles = verify_nll(summary, generation_lock, config)
        result = joint(generation, profiles, generation_lock, config)
        result.update(generation_receipt_sha256=generation_sha, open_nll_summary_sha256=nll_sha)
    result["nll_admission_sha256"] = lock_sha
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
