"""Plan E-02 M using only open pilot receipts, with no path to sealed inputs."""
import argparse
from datetime import datetime
import hashlib
import json
from math import isfinite, sqrt
from pathlib import Path
import re
from statistics import NormalDist, mean, stdev


SHA = re.compile(r"[0-9a-f]{64}")
ARMS = ("dp6", "fp8_layer", "q4_0_layer", "shared", "private", "pruned", "mixed_equal")
REPAIRS = {"gate", "up", "down", "links", "coef", "mask"}
POSITIONS = 63


def read(path, expected=None):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"{path.name} SHA256 mismatch")
    return json.loads(raw), digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def preparation_digest(prep):
    binding = {"train": prep["train_token_sha256"], "validation": prep["validation_token_sha256"],
               "repairs": {arm: prep[arm]["repair_tensors"] for arm in ("shared", "private")},
               "codec": prep["codec_data_sha256"], "serialization": prep["serialization"]}
    canonical = json.dumps(binding, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def case_duration(row):
    return max(row["wall_s"], row["elapsed_s"])


def verify_preparation(row, task, layer, manifest_sha):
    prep = row["preparation"]
    require((prep["layer"], prep["encoded_experts"], prep["validated_matrices"]) == (layer, 256, 768),
            "Incomplete full expert layer")
    for field in ("train_token_sha256", "validation_token_sha256"):
        require(prep[field] == task[field] and all(SHA.fullmatch(x) for x in prep[field]), "Calibration binding changed")
    require(len(prep["train_token_sha256"]) == 12 and len(prep["validation_token_sha256"]) == 3,
            "Incomplete frozen calibration")
    shapes = prep["serialization"]
    for arm in ("q4_0", "q4_0_repair", "mixed_equal"):
        meta = shapes[arm]
        pieces = ("quant_payload_bytes", "descriptor_and_header_bytes", "header_alignment_bytes",
                  "tail_alignment_bytes", "repair_payload_bytes")
        require(meta["descriptor_count"] == 768 and sum(meta[name] for name in pieces) == meta["layer_bytes"]
                and SHA.fullmatch(meta["metadata_sha256"]), "Invalid serialized byte census")
    require(shapes["q4_0_repair"]["layer_bytes"] == shapes["mixed_equal"]["layer_bytes"]
            and shapes["q4_0"]["quant_payload_bytes"] == prep["q4_bytes_observed"]
            and shapes["mixed_equal"]["quant_payload_bytes"] == prep["mixed_bytes_observed"],
            "Failed equal-byte control")
    require(set(prep["codec_data_sha256"]) == {"q4_0", "mixed_equal"}
            and all(SHA.fullmatch(x) for x in prep["codec_data_sha256"].values()), "Missing external codec binding")
    for arm in ("shared", "private"):
        tensors = prep[arm]["repair_tensors"]
        digests = {name: meta["sha256"] for name, meta in tensors.items()}
        require(set(tensors) == REPAIRS and all(SHA.fullmatch(x) for x in digests.values())
                and sum(meta["bytes"] for meta in tensors.values()) == shapes["q4_0_repair"]["repair_payload_bytes"]
                and task["repair_tensor_hashes"][arm] == digests, "Missing or changed repair tensors")
    require(preparation_digest(prep) == manifest_sha, "Pilot preparation SHA changed")
    return {
        "train_token_sha256": prep["train_token_sha256"], "validation_token_sha256": prep["validation_token_sha256"],
        "repair_tensor_hashes": task["repair_tensor_hashes"],
        "codec_data_sha256": prep["codec_data_sha256"],
        "serialization": shapes, "frozen_tensor_count": row["frozen_tensor_count"],
    }


def pilot(terminal_path, manifest_path, open_lock, config):
    terminal, terminal_sha = read(terminal_path)
    manifest, manifest_sha = read(manifest_path, terminal["plan_sha256"])
    require(terminal["stage"] == manifest["stage"] == "pilot" and terminal["status"] == "complete"
            and not terminal["missing"] and not terminal["timeouts"] and terminal["mode"] == manifest["mode"] == "fixed"
            and terminal["profile_sha256"] == manifest["profile_sha256"]
            and terminal["protocol_sha256"] == manifest["protocol_sha256"] == config["protocol_sha256"]
            and terminal["required_tokens"] == manifest["required_tokens"] == POSITIONS
            and terminal["require_match"] is manifest["require_match"] is True
            and terminal["timeout_s"] == manifest["timeout_s"] == config["constraints"]["case_cap_s"]
            and manifest["startup_s"] == config["constraints"]["startup_cap_s"]
            and SHA.fullmatch(manifest["preparation_sha256"]), "Invalid fixed open pilot")
    tasks = manifest["tasks"]
    expected = open_lock["split"]["pilot"]
    require(len(tasks) == len(expected) == len(terminal["receipts"]) == manifest["planned_tasks"],
            "Incomplete pilot family panel")
    require([entry["domain"] for entry in expected] == config["domains_in_order"], "Open strata order changed")
    cases, preparations, row_shas = [], [], []
    layer = int(terminal["package_id"].split("-L")[1].split("-")[0])
    require(layer in config["layers"]
            and terminal["package_id"] == manifest["package_id"] == f"E-02-L{layer}-pilot",
            "Wrong layer pilot package")
    for i, (task, family, digest) in enumerate(zip(tasks, expected, terminal["receipts"], strict=True)):
        receipt, row_sha = read(terminal_path.parent / f"case-{i:05d}.json", digest)
        row = receipt["row"]
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        if i % 2:
            order = order[::-1]
        require(receipt["plan_sha256"] == manifest_sha and task["case_id"] == row["case_id"]
                and task["family"] == family["id"] and task["open"] is True
                and task["context"] == POSITIONS + 1 and task["ordinal"] == i and row["ordinal"] == i + 1
                and task["input_sha256"] == row["input_sha256"] == family["full_sha256"]
                and row["layer"] == layer and row["token_match"] is True and row["stop"] == "fixed"
                and row["tokens"] == POSITIONS and row["token_sha256"] == family["full_sha256"]
                and row["output_token_sha256"] == config["open_target_token_sha256"][family["id"]]
                and len(row["activation_sha256"]) == 3 and all(SHA.fullmatch(x) for x in row["activation_sha256"])
                and tuple(row["arm_order"]) == order and set(row["scores"]) == set(ARMS),
                "Open family or paired-arm binding mismatch")
        require(all(score["tokens"] == POSITIONS and isfinite(score["nll_sum"]) and score["nll_sum"] >= 0
                    for score in row["scores"].values()), "Incomplete score on pilot family")
        require(0 < row["elapsed_s"] <= row["wall_s"] + .02 and 0 < case_duration(row) <= terminal["timeout_s"]
                and row["cuda_free_after_case"] > 0 and row["preparation"]["min_cuda_free_after_init"] > 0,
                "Invalid pilot wall or memory observation")
        preparations.append(verify_preparation(row, task, layer, manifest["preparation_sha256"]))
        row_shas.append(row_sha)
        cases.append(row)
    require(all(p == preparations[0] for p in preparations), "Layer initialization changed between open families")
    worker, worker_sha = read(terminal_path.parent / "worker.json")
    cap_start, cap_case = manifest["startup_s"], terminal["timeout_s"]
    observed_start = worker["startup_wall_s"]
    require(0 < observed_start <= cap_start
            and all(0 <= sum(r["preparation"][k] for k in ("capture_and_encode_s", "training_s")) <= observed_start
                    for r in cases), "Unbound layer preparation time")
    margin = config["constraints"]["time_margin"]
    p95_reserved = margin * max(case_duration(r) for r in cases)
    start_reserved = observed_start * margin
    return {
        "layer": layer, "case": cases, "fits_unchanged_caps": start_reserved <= cap_start and p95_reserved <= cap_case,
        "observed_startup_s": observed_start, "startup_with_margin_s": start_reserved, "startup_cap_s": cap_start,
        "max_observed_case_s": p95_reserved / margin, "guarded_case_s": p95_reserved, "case_cap_s": cap_case,
        "min_observed_cuda_free_bytes": min(min(r["cuda_free_after_case"], r["preparation"]["min_cuda_free_after_init"])
                                           for r in cases),
        "max_observed_cuda_reserved_bytes": max(r["peak_cuda_reserved"] for r in cases),
        "profile_sha256": terminal["profile_sha256"], "terminal_sha256": terminal_sha,
        "pilot_manifest_sha256": manifest_sha, "pilot_worker_sha256": worker_sha,
        "pilot_case_sha256": row_shas, "preparation_sha256": manifest["preparation_sha256"],
        "same_preparation": preparations[0],
    }


def precision(cases, contrasts, sizes):
    z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.80)
    result = {}
    for candidate, reference in contrasts:
        effects = [
            [(row["scores"][candidate]["nll_sum"] - row["scores"][reference]["nll_sum"]) / POSITIONS for row in rows]
            for rows in cases
        ]
        aggregate = [mean(family) for family in zip(*effects, strict=True)]
        spread = stdev(aggregate)
        result[f"{candidate}_minus_{reference}"] = {
            "pilot_deltas_nat_per_token": aggregate, "pilot_mean": mean(aggregate),
            "across_family_sd_planning_scale": spread, "within_stratum_sd": None, "stratified_pilot_ci95": None,
            "mde_at_80_percent": ({n: {"pooled_sd": z * spread / sqrt(n), "double_sd": 2 * z * spread / sqrt(n)}
                                   for n in sizes} if spread > 0 else None),
        }
    return result


def decide(by_layer, remaining_gpu_s, now, config):
    require(isfinite(remaining_gpu_s) and remaining_gpu_s >= 0, "Invalid available exclusive allocation")
    cutoff = datetime.fromisoformat(config["constraints"]["queue_cutoff_utc"].replace("Z", "+00:00"))
    require(now.tzinfo is not None and now.utcoffset() is not None, "UTC offset required")
    until_cutoff = max(0.0, (cutoff - now).total_seconds())
    available = min(remaining_gpu_s, until_cutoff)
    layers = config["layers"]
    require(set(by_layer) == set(layers), "Need all three full open pilots")
    observations = [by_layer[layer] for layer in layers]
    viable = all(row["fits_unchanged_caps"] for row in observations)
    recovery = max(row["startup_cap_s"] for row in observations) + max(row["guarded_case_s"] for row in observations)
    sizes = config["panel_sizes"]
    table = []
    for n in sizes:
        planned = {r["layer"]: r["startup_cap_s"] + r["case_cap_s"] + (n - 1) * r["guarded_case_s"]
                   for r in observations}
        eta = sum(planned.values()) + recovery
        table.append({"families": n, "families_per_domain": n // 3, "full_cases": len(layers) * n,
                      "seconds_by_layer": planned, "recovery_reserve_s": recovery,
                      "eta_s": eta, "fits": viable and eta <= available})
    chosen = max((x["families"] for x in table if x["fits"]), default=0)
    contrasts = config["precision"]["contrasts"]
    precision_by_scope = {f"L{layer}": precision([by_layer[layer]["case"]], contrasts, sizes) for layer in layers}
    precision_by_scope["three_layer_equal_weight"] = precision([r["case"] for r in observations], contrasts, sizes)
    return {
        "id": config["id"], "status": "eligible_pending_M" if chosen else "open_pilot_only",
        "implicit_authorization": False, "closed_commitment_sha256": config["closed_commitment_sha256"],
        "reserved_allocation_s": remaining_gpu_s, "seconds_before_cutoff": until_cutoff, "available_s": available,
        "decision_as_of": now.isoformat(), "selected_closed_balanced_prefix_count": chosen,
        "per_domain": chosen // 3, "layers": layers, "candidates": table,
        "pilot_evidence_by_layer": {layer: {k: v for k, v in by_layer[layer].items() if k != "case"}
                                    for layer in layers},
        "precision_nat_per_token": precision_by_scope,
        "precision_limit": config["precision"]["planning_mde"],
        "required_before_execution": config["constraints"]["memory_and_binding"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("admission", "protocol", "open-lock"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--pilot", action="append", nargs=2, type=Path, required=True, metavar=("TERMINAL", "PLAN"))
    parser.add_argument("--remaining-gpu-s", required=True, type=float)
    parser.add_argument("--as-of-utc", required=True)
    args = parser.parse_args()
    config, config_sha = read(args.admission)
    read(args.protocol, config["protocol_sha256"])
    open_lock, lock_sha = read(args.open_lock, config["open_lock_sha256"])
    require(open_lock["eval_commitment_sha256"] == config["closed_commitment_sha256"], "Closed commitment changed")
    loaded = [pilot(terminal, manifest, open_lock, config) for terminal, manifest in args.pilot]
    by_layer = {entry["layer"]: entry for entry in loaded}
    require(len(loaded) == len(by_layer) == len(config["layers"]), "Duplicate or missing layer pilot")
    result = decide(by_layer, args.remaining_gpu_s, datetime.fromisoformat(args.as_of_utc.replace("Z", "+00:00")), config)
    result.update(admission_sha256=config_sha, protocol_sha256=config["protocol_sha256"], open_lock_sha256=lock_sha)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
