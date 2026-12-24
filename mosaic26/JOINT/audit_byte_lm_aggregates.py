"""Validate a complete published CPU FP32 test summary without article rows."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

from mosaic26.JOINT import paired


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(actual, expected, label):
    require(type(actual) in (int, float) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), label)


def interval(row, key):
    bounds = row[key]
    require(isinstance(bounds, list) and len(bounds) == 2
            and all(type(x) in (int, float) and math.isfinite(x) for x in bounds)
            and bounds[0] <= bounds[1], f"Invalid {key}")
    return bounds


def no_article_rows(value):
    if isinstance(value, dict):
        forbidden = {"doc_id", "article_id", "window_id", "article_sha256", "routes_by_document"}
        require(not (value.keys() & forbidden), "Unexpected article-level fields")
        require("docs" not in value or type(value["docs"]) is int, "Unexpected private document rows")
        require(not {"sha256", "bytes", "nll_sum"} <= value.keys(), "Unexpected per-article NLL")
        for item in value.values():
            no_article_rows(item)
    elif isinstance(value, list):
        for item in value:
            no_article_rows(item)


def payloads(value):
    if isinstance(value, dict):
        if {"primary", "secondary", "direct", "primary_extension"} <= value.keys():
            yield value
        else:
            for item in value.values():
                yield from payloads(item)


def audit(freeze_raw, result_raw, expected_sha, receipt_raw=None, intake_raw=None):
    sha = hashlib.sha256(freeze_raw).hexdigest()
    require(sha == expected_sha, "Freeze SHA mismatch")
    freeze = json.loads(freeze_raw)
    require(freeze["protocol"] == "mosaic26-equal-byte-freeze-r1"
            and freeze["test_execution"] == "cpu_fp32", "Wrong freeze protocol")
    statistics_sha = hashlib.sha256(Path(paired.__file__).read_bytes()).hexdigest()
    require(statistics_sha == freeze["artifacts"]["statistics"]["sha256"], "Statistics source SHA mismatch")
    exported = json.loads(result_raw)
    no_article_rows(exported)
    matches = list(payloads(exported))
    require(len(matches) == 1, "Expected exactly one standard paired.py summary")
    summary, = matches
    test = freeze["data"]["test"]
    require(summary["freeze_sha256"] == sha and summary["test_execution"] == "cpu_fp32",
            "Summary identity mismatch")
    if "split_sha256" in summary:
        require(summary["split_sha256"] == test["sha256"], "Test split SHA mismatch")
    else:
        require(receipt_raw is not None, "The reduced public export requires its execution receipt")
    if receipt_raw is not None:
        receipt=json.loads(receipt_raw)
        no_article_rows(receipt)
        require(receipt["exit_code"]==0 and receipt["completed_checkpoints"]==41
                and receipt["freeze_sha256"]==sha and receipt["test_execution"]=="cpu_fp32"
                and receipt["aggregate_sha256"]==hashlib.sha256(result_raw).hexdigest(),
                "Public execution receipt does not bind the full aggregate")
        for key in ("freeze_commit","freeze_sha256","test_execution","completed_checkpoints",
                    "score_start_utc","score_resume_utc","score_finish_utc",
                    "sum_evaluation_seconds","peak_child_rss_kib"):
            require(summary[key]==receipt[key],f"Execution receipt differs on {key}")
        times = [datetime.fromisoformat(value) for value in
                 (receipt["score_start_utc"], *receipt["score_resume_utc"], receipt["score_finish_utc"])]
        require(times == sorted(times) and all(t.utcoffset() is not None for t in times),
                "Invalid execution chronology")
        wall_seconds = (times[-1] - times[0]).total_seconds()
        close(summary["score_wall_seconds"],wall_seconds,"Incorrect wall time including interruption")
        require(0 < receipt["sum_evaluation_seconds"] <= wall_seconds
                and receipt["peak_child_rss_kib"] > 0,"Invalid execution resource totals")
    require((summary["bootstrap_seed"], summary["bootstrap_repeats"])
            == (paired.BOOT_SEED, paired.BOOT_REPEATS), "Wrong bootstrap settings")
    require(summary["confirmatory_seed_count"] is True, "Missing three-start primary comparison")
    for obj in (exported, summary):
        for key in ("completed_checkpoints", "total_checkpoints", "ready_checkpoints"):
            if key in obj:
                require(obj[key] == 41, f"Wrong {key}")
        if "complete" in obj:
            require(obj["complete"] is True, "Partial export")
        if "test_manifest_sha256" in obj:
            require(obj["test_manifest_sha256"] == test["manifest_sha256"], "Test manifest SHA mismatch")
    jobs = {(row["candidate"],row["seed"]): row for row in freeze["runs"]}
    selected = {(label,seed) for label,seeds in freeze["test_candidate_seeds"].items() for seed in seeds}
    require(jobs.keys() == selected and len(jobs) == 41, "Freeze must bind exactly 41 unique jobs")
    require(len({row["weight_sha256"] for row in jobs.values()}) == 41, "Duplicate frozen weight")
    if intake_raw is not None:
        intake=json.loads(intake_raw)
        require(hashlib.sha256(intake_raw).hexdigest()==freeze["source_registries"]["e"]["sha256"],
                "Weight intake SHA differs from the freeze")
        by_id={row["job"]:row for row in intake["runs"]}
        require(len(by_id)==len(intake["runs"])==41 and intake["available_weights"]==41
                and by_id.keys()=={row["job_id"] for row in jobs.values()}, "Incomplete E weight intake")
        for job in jobs.values():
            origin=by_id[job["job_id"]]
            require(all(origin[key]==job[key] for key in ("weight_sha256","log_sha256","seed","target_steps")),
                    f"Weight intake differs for {job['job_id']}")
    seen = {}
    scores = {}

    def contrast(row, seeds, weights, pair=None):
        require(row["weights"] == weights and set(row["starts"]) == {str(seed) for seed in seeds},
                "Contrast or paired seeds differ from the freeze")
        require(row["docs"] == test["documents"] and row["bytes_per_start"] == test["bytes"] - test["documents"],
                "Unexpected scored article or byte count")
        if pair:
            require(row["pair"] == pair, "Unexpected pair")
            require("delta_byte_ppl_percent" in row, "Missing relative PPL")
        per_seed = []
        for seed in seeds:
            start = row["starts"][str(seed)]
            if pair:
                require(("left_sha256" in start)==("right_sha256" in start),"Partial pair weight SHA")
                hashes = ({pair[0]: start["left_sha256"], pair[1]: start["right_sha256"]}
                          if "left_sha256" in start else None)
                nll = {pair[0]: start["left_nll"], pair[1]: start["right_nll"]}
            else:
                hashes, nll = start.get("weight_sha256"), start["nll"]
            if hashes is None:
                require(intake_raw is not None and receipt_raw is not None,
                        "The reduced public export requires the frozen E weight intake and execution receipt")
                hashes={model:jobs[model,seed]["weight_sha256"] for model in weights}
            require(weights.keys() == hashes.keys() == nll.keys(), "Incomplete per-start aggregate")
            for model in weights:
                key = (model, seed)
                require(hashes[model] == jobs[key]["weight_sha256"], f"Incorrect weight SHA: {key}")
                require(type(nll[model]) in (int, float) and math.isfinite(nll[model])
                        and nll[model] >= 0, "Invalid aggregate NLL")
                close(nll[model], scores.setdefault(key,nll[model]), f"Conflicting repeated aggregate: {key}")
                seen[key] = hashes[model]
            delta = sum(weights[model] * nll[model] for model in weights)
            close(start["delta_nll"], delta, "Inconsistent per-start contrast")
            per_seed.append(start["delta_nll"])
        close(row["delta_nll"], statistics.fmean(per_seed), "Incorrect mean contrast")
        if pair:
            for label in ("left_nll", "right_nll"):
                close(row[label], statistics.fmean(start[label] for start in row["starts"].values()),
                      f"Incorrect mean {label}")
            close(row["delta_byte_ppl_percent"], 100*math.expm1(row["delta_nll"]), "Incorrect PPL change")
        interval(row, "article_ci95")
        probability=row["article_p_two_sided"]
        require(type(probability) in (int,float) and math.isfinite(probability)
                and 1/(paired.BOOT_REPEATS+1) <= probability <= 1, "Invalid document bootstrap p-value")
        grid=probability*(paired.BOOT_REPEATS+1)
        require(abs(grid-round(grid)) <= 1e-8, "p-value is off the frozen bootstrap grid")
        if len(seeds) >= 2:
            spread = statistics.stdev(per_seed)
            close(row["seed_sd"], spread, "Incorrect seed standard deviation")
        else:
            require(row["seed_sd"] is None, "One start does not estimate seed deviation")
        if len(seeds) >= 3:
            width=paired.T95[min(len(seeds)-2,29)]*spread/math.sqrt(len(seeds))
            for actual, expected in zip(interval(row,"seed_t_ci95"),
                                        (row["delta_nll"]-width,row["delta_nll"]+width),strict=True):
                close(actual,expected,"Incorrect seed t interval")
        else:
            require(row["seed_t_ci95"] is None, "Seed t interval requires three starts")

    def pair_test(row, seeds, pair):
        contrast(row,seeds,{pair[0]:1,pair[1]:-1},pair)

    seeds, primary = freeze["seeds"], freeze["primary"]
    pair_test(summary["primary"],seeds,primary)
    expansion = summary["primary_extension"]
    require(set(expansion) == {"additional_starts","all_starts"}, "Missing primary extension view")
    additional = freeze["extension"]["seeds"]
    pair_test(expansion["additional_starts"],additional,primary)
    pair_test(expansion["all_starts"],seeds+additional,primary)
    adjusted = summary["secondary"]
    for row, labels in zip(adjusted,freeze["secondary"],strict=True):
        pair_test(row,seeds,labels)
    interaction = summary["tree_specialization_interaction"]
    require(freeze["tree_specialization_interaction"] and interaction is not None, "Missing Tree×A interaction")
    contrast(interaction,seeds,{"ab":1,"tree":-1,"spec":-1,"mid":1})
    holm_family = [*adjusted,interaction]
    running = 0.0
    for remaining,row in zip(range(len(holm_family),0,-1),
                             sorted(holm_family,key=lambda row:row["article_p_two_sided"]),strict=True):
        running=max(running,min(1,remaining*row["article_p_two_sided"]))
        close(row["article_p_holm"],running,"Incorrect Holm correction")
    endpoints = [summary["primary"],*expansion.values()]
    for row, plan in zip(summary["direct"],freeze["direct"],strict=True):
        required_keys = {"control", "metric", "seed", "pair", "steps", "budget_by_arm"}
        require(required_keys <= row.keys()
                and all(row[key]==value for key,value in plan.items() if key in row)
                and row["confirmatory_seed_count"] is False, "Incorrect frozen direct comparison")
        numerator,denominator=plan["budget_by_arm"]
        close(row["budget_difference_percent"],100*(numerator/denominator-1),"Incorrect direct budget")
        pair_test(row["analysis"],[plan["seed"]],plan["pair"])
        endpoints.append(row["analysis"])
    require(all("article_p_holm" not in row for row in endpoints), "Incorrect Holm family membership")
    require(seen.keys() == selected, "Incomplete weight coverage in aggregate comparisons")
    return {
        "schema":"mosaic26-byte-lm-aggregate-audit-r1",
        "freeze_sha256":sha,"summary_sha256":hashlib.sha256(result_raw).hexdigest(),
        "statistics_sha256":statistics_sha,"test_execution":"cpu_fp32",
        "execution_receipt_sha256":hashlib.sha256(receipt_raw).hexdigest() if receipt_raw is not None else None,
        "finished_utc":receipt["score_finish_utc"] if receipt_raw is not None else None,
        "split_sha_verified_from_summary":"split_sha256" in summary,
        "weight_intake_sha256":hashlib.sha256(intake_raw).hexdigest() if intake_raw is not None else None,
        "frozen_test_split_sha256":test["sha256"],
        "models_verified_by_weight_sha":len(seen),"documents":test["documents"],
        "bootstrap_repeats":paired.BOOT_REPEATS,"secondary_holm_tests":len(holm_family),
        "direct_tests":len(summary["direct"]),
        "document_intervals":"shape, finiteness, ordering, cohort and bootstrap settings verified on aggregates",
        "seed_intervals":"recomputed from per-start aggregates",
        "primary":{"pair":primary,**{key:summary["primary"][key] for key in
                   ("delta_nll","article_ci95","seed_t_ci95","article_p_two_sided")}},
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("freeze",type=Path)
    parser.add_argument("summary",type=Path)
    parser.add_argument("--freeze-sha256",required=True)
    parser.add_argument("--source-commit")
    parser.add_argument("--receipt",type=Path)
    parser.add_argument("--intake",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    receipt = args.receipt.read_bytes() if args.receipt else None
    intake = args.intake.read_bytes() if args.intake else None
    result=audit(args.freeze.read_bytes(),args.summary.read_bytes(),args.freeze_sha256,receipt,intake)
    if args.source_commit:
        result["source_commit"]=args.source_commit
    text=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if args.output:
        with args.output.open("x",encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text,end="")


if __name__=="__main__":
    main()
