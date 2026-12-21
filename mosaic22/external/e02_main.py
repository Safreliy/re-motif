"""Plan and recalculate the E-02 held-out comparison from authorized artifacts."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

from mosaic22.external.e02_admission import POSITIONS, SHA, preparation_digest, read, require, verify_preparation
from mosaic22.model.runtime import bound, rooted, token_sha


SIZING_SHA = "5cfe1f7714e1652924dd049758584941d01ca57e7c0a9d150a052831b55c2171"
OPEN_SHA = "ee86235ac9cf8ea4d4b147b17c21c4f418faf8b413dc8e60c4308928064f02a8"
EVAL_SHA = "ee0883709d5e1f0ed92441a1bc99781f7862ce460b1e4fe3a961fb53079371ec"
PROTOCOL_SHA = "62c61a061530fb3ac28d6c77d63f8c47e5f98d6f56e3a82bd6bf1344327b9aeb"
LAYERS = (0, 20, 39)
DOMAINS = ("technical", "code", "prose")
ARMS = ("dp6", "fp8_layer", "q4_0_layer", "shared", "private", "pruned", "mixed_equal")
CONTRASTS = tuple((arm, "q4_0_layer") for arm in ARMS if arm != "q4_0_layer") + (
    ("shared", "private"), ("shared", "mixed_equal"),
)
FAMILIES = 18
ROOT = "E:/MosaicXXII"


def family_index(records):
    require(len(records) == FAMILIES, "The complete F01–F18 census is required")
    result = {}
    seen = set()
    for i, record in enumerate(records):
        name, domain = f"F{i + 1:02d}", DOMAINS[i % len(DOMAINS)]
        require((record["id"], record["domain"]) == (name, domain)
                and all(SHA.fullmatch(record[k]) for k in ("file_sha256", "token_sha256", "source_sha256"))
                and record["source_sha256"] not in seen, "Held-out order or source family changed")
        result[name] = record
        seen.add(record["source_sha256"])
    require(len({record["token_sha256"] for record in records}) == FAMILIES, "Duplicate held-out prompt")
    return result


def estimate(path):
    numeric, _ = read(path, SIZING_SHA)
    require(numeric["selected_closed_balanced_prefix_count"] == FAMILIES
            and numeric["layers"] == list(LAYERS) and numeric["closed_commitment_sha256"] == EVAL_SHA
            and not numeric["implicit_authorization"], "E-02 sizing does not match the fixed panel")
    return numeric


def validate_proof(proof):
    require(proof["decision"] == "GO" and proof["stage"] == "M" and proof["package"] == "E-02"
            and proof["sizing_sha256"] == SIZING_SHA and proof["evaluation_manifest_sha256"] == EVAL_SHA
            and proof["protocol_sha256"] == PROTOCOL_SHA and proof["families"] == FAMILIES
            and proof["layers"] == list(LAYERS) and SHA.fullmatch(proof["runner_audit_sha256"])
            and SHA.fullmatch(proof["operator_preflight_sha256"])
            and set(proof["layer_preparation_sha256"]) == {str(layer) for layer in LAYERS}
            and all(SHA.fullmatch(value) for value in proof["layer_preparation_sha256"].values()), "Missing M-E-02 release authorization")


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def local_directory(value):
    directory = PurePosixPath(value)
    require(not directory.is_absolute() and ".." not in directory.parts and ":" not in value and "\\" not in value
            and str(directory) != ".", "Deployment path must be relative to XXII")
    return directory.as_posix()


def tasks_for(layer, families, prepared):
    package = f"E-02-L{layer}-main"
    return [{"case_id": f"{package}/{case_id}", "family": case_id, "domain": record["domain"], "open": False,
             "ordinal": i, "context": POSITIONS + 1, "input_sha256": record["token_sha256"],
             **{k: prepared[k] for k in ("train_token_sha256", "validation_token_sha256", "repair_tensor_hashes")}}
            for i, (case_id, record) in enumerate(families.items())]


def build_plan(layer, family_records, sizing, proof_sha, deploy, min_vram, cases_sha):
    release = local_directory(deploy)
    evidence = sizing["pilot_evidence_by_layer"][str(layer)]
    package = f"E-02-L{layer}-main"
    prefix = f"{ROOT}/{release}"
    return {
        "stage": "main", "package_id": package, "e02_layer": layer, "required_tokens": POSITIONS,
        "mode": "fixed", "require_match": True, "planned_tasks": FAMILIES,
        "startup_s": 300, "timeout_s": 180, "series_s": 7200,
        "profile_sha256": evidence["profile_sha256"], "proof": f"{release}/proof.json",
        "proof_sha256": proof_sha, "protocol": f"{release}/mosaic22/external/e02-protocol.json",
        "protocol_sha256": PROTOCOL_SHA, "preparation_sha256": evidence["preparation_sha256"],
        "minimum_free_vram_bytes": min_vram, "minimum_free_host_bytes": 2147483648,
        "prior": {"terminal": f"queue/E-02-L{layer}-pilot/terminal.json", "sha256": evidence["terminal_sha256"]},
        "tasks": tasks_for(layer, family_records, evidence["same_preparation"]),
        "command": ["D:/MosaicXI/env/Scripts/python.exe", "-IB",
                    f"{prefix}/mosaic22/external/e02_worker.py", "--root", ROOT,
                    "--binding", f"{prefix}/profile-L{layer}.json", "--binding-sha256", evidence["profile_sha256"],
                    "--inputs", f"{ROOT}/S-open-v3/open", "--wheel", f"{ROOT}/E-local-v1/wheel/gguf-0.19.0-py3-none-any.whl",
                    "--open-lock", f"{prefix}/mosaic22/external/e02-open.json", "--open-lock-sha256", OPEN_SHA,
                    "--source-dir", f"{prefix}/source", "--layer", str(layer), "--tile", "0",
                    "--cases", f"{prefix}/cases-L{layer}.json", "--cases-sha256", cases_sha,
                    "--evaluation-lock", f"{prefix}/eval/manifest.json", "--evaluation-dir", f"{prefix}/eval",
                    "--evaluation-proof", f"{prefix}/proof.json", "--evaluation-proof-sha256", proof_sha,
                    "--preparation-sha256", evidence["preparation_sha256"]],
    }


def floor_from_pilot(prior, evidence, layer):
    terminal, _ = read(prior, evidence["terminal_sha256"])
    require(terminal["stage"] == "pilot" and terminal["status"] == "complete"
            and terminal["package_id"] == f"E-02-L{layer}-pilot"
            and terminal["profile_sha256"] == evidence["profile_sha256"]
            and terminal["receipts"] == evidence["pilot_case_sha256"] and len(terminal["receipts"]) == 3,
            "E-02 requires all three exact completed same-layer open cases")
    reserved = []
    for i, digest in enumerate(terminal["receipts"]):
        receipt, _ = read(prior.parent / f"case-{i:05d}.json", digest)
        row = receipt["row"]
        require(receipt["plan_sha256"] == terminal["plan_sha256"] and row["layer"] == layer
                and preparation_digest(row["preparation"]) == evidence["preparation_sha256"],
                "Pilot case or preparation SHA changed before main")
        reserved.extend([row["peak_cuda_reserved"], row["preparation"]["peak_cuda_reserved"]])
    require(all(type(value) is int and value > 0 for value in reserved), "Missing peak CUDA evidence")
    return max(reserved)


def eval_ids(directory, record):
    path = bound(rooted(directory, f"{record['id']}.json"), record["file_sha256"])
    source = json.loads(path.read_bytes())
    ids = source["ids"]
    require(all(source[key] == record[key] for key in ("id", "domain", "source_sha256", "token_sha256"))
            and len(ids) == POSITIONS + 1 and token_sha(ids) == record["token_sha256"], "Held-out token binding changed")
    return ids


def verified_rows(terminal_path, plan_path, layer, families, evidence, evaluation_dir):
    terminal, terminal_sha = read(terminal_path)
    plan, plan_sha = read(plan_path, terminal["plan_sha256"])
    frozen = tasks_for(layer, families, evidence["same_preparation"])
    require(plan["tasks"] == frozen and plan["package_id"] == terminal["package_id"] == f"E-02-L{layer}-main"
            and plan["stage"] == terminal["stage"] == "main" and plan["require_match"] is terminal["require_match"] is True
            and plan["mode"] == terminal["mode"] == "fixed" and plan["required_tokens"] == terminal["required_tokens"] == POSITIONS
            and plan["profile_sha256"] == terminal["profile_sha256"] == evidence["profile_sha256"]
            and plan["preparation_sha256"] == evidence["preparation_sha256"] and plan["protocol_sha256"] == PROTOCOL_SHA,
            "Receipt does not match the locked main comparison")
    todo = terminal["receipts"]
    require(len(todo) <= FAMILIES and terminal["missing"] == [x["case_id"] for x in frozen[len(todo):]],
            "Main receipt has a gap or inconsistent missing census")
    rows, timeouts = {}, []
    for i, (task, digest) in enumerate(zip(frozen, todo)):
        receipt, _ = read(terminal_path.parent / f"case-{i:05d}.json", digest)
        row = receipt["row"]
        name = task["family"]
        require(receipt["plan_sha256"] == plan_sha and row["case_id"] == task["case_id"]
                and row["input_sha256"] == task["input_sha256"], "Main case receipt binding")
        if row["stop"] == "timeout":
            timeouts.append(row["case_id"])
            continue
        ids = eval_ids(evaluation_dir, families[name])
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        if i % 2:
            order = order[::-1]
        require(row["stop"] == "fixed" and row["token_match"] is True and row["tokens"] == POSITIONS
                and row["layer"] == layer and row["ordinal"] == i + 1 and row["token_sha256"] == token_sha(ids)
                and row["output_token_sha256"] == token_sha(ids[1:]) and set(row["scores"]) == set(ARMS)
                and tuple(row["arm_order"]) == order and len(row["activation_sha256"]) == 3
                and all(SHA.fullmatch(value) for value in row["activation_sha256"]), "Main completion or score binding")
        require(all(score["tokens"] == POSITIONS and math.isfinite(score["nll_sum"]) and score["nll_sum"] >= 0
                    for score in row["scores"].values()), "Nonfinite or mismatched NLL positions")
        preparation = verify_preparation(row, task, layer, plan["preparation_sha256"])
        require(preparation == evidence["same_preparation"], "Frozen preparation does not match open pilot")
        rows[name] = row
    require(timeouts == terminal["timeouts"], "NLL timeout census mismatch")
    return rows, {"terminal_sha256": terminal_sha, "plan_sha256": plan_sha, "queue_status": terminal["status"],
                  "missing_case_ids": [name for name in families if name not in rows], "timeouts": timeouts}


def recalculate(families, by_layer, completed_layers=None):
    import numpy as np

    completed_layers = set(by_layer) if completed_layers is None else completed_layers
    complete = {layer: layer in completed_layers and list(rows) == list(families) for layer, rows in by_layer.items()}
    draws = np.random.default_rng(220224).integers(FAMILIES // 3, size=(10000, 3, FAMILIES // 3))
    indices = 3 * draws + np.arange(3)[None, :, None]
    scopes = {f"L{layer}": [rows] for layer, rows in by_layer.items()}
    if all(complete.get(layer) for layer in LAYERS):
        scopes["equal_layer_average"] = [by_layer[layer] for layer in LAYERS]
    output = {}
    for scope, rows_by_layer in scopes.items():
        valid = scope == "equal_layer_average" or complete[int(scope[1:])]
        names = [name for name in families if all(name in r for r in rows_by_layer)]
        contrasts = {}
        for candidate, reference in CONTRASTS:
            deltas = np.array([sum((rows[name]["scores"][candidate]["nll_sum"] -
                                   rows[name]["scores"][reference]["nll_sum"]) / POSITIONS for rows in rows_by_layer)
                               / len(rows_by_layer) for name in names])
            ci = np.quantile(deltas[indices].mean(axis=(1, 2)), [.025, .975], method="linear").tolist() if valid else None
            contrasts[f"{candidate}_minus_{reference}"] = {"delta_nat_per_token": float(deltas.mean()) if len(deltas) else None,
                                                             "ci95": ci, "by_family": dict(zip(names, deltas.tolist()))}
        per_arm = {}
        for arm in ARMS:
            tested = [rows[name] for rows in rows_by_layer for name in names]
            scores = [row["scores"][arm] for row in tested]
            nmse = [row["nmse"][arm] for row in tested if arm in row["nmse"]]
            per_arm[arm] = {"nll_sum": sum(score["nll_sum"] for score in scores),
                            "target_positions": sum(score["tokens"] for score in scores),
                            "elapsed_s": sum(score["elapsed_s"] for score in scores),
                            "local_nmse": float(np.mean(nmse)) if nmse else None}
        output[scope] = {"paired_families": len(names), "status": "complete" if valid else "incomplete",
                         "contrasts": contrasts, "arms": per_arm}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sizing", "proof", "evaluation-lock"):
        parser.add_argument("--" + name, required=True, type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    builder = sub.add_parser("build")
    builder.add_argument("--out", required=True, type=Path)
    builder.add_argument("--deploy-relative", required=True)
    builder.add_argument("--profile", nargs=3, action="append", required=True, metavar=("LAYER", "PROFILE", "PRIOR_TERMINAL"))
    replay = sub.add_parser("recalculate")
    replay.add_argument("--evaluation-dir", required=True, type=Path)
    replay.add_argument("--run", nargs=3, action="append", required=True, metavar=("LAYER", "TERMINAL", "PLAN"))
    args = parser.parse_args()
    proof, proof_sha = read(args.proof)
    validate_proof(proof)
    sizing = estimate(args.sizing)
    require(proof["layer_preparation_sha256"] ==
            {key: value["preparation_sha256"] for key, value in sizing["pilot_evidence_by_layer"].items()},
            "M proof does not bind the exact per-layer preparations")
    raw, _ = read(args.evaluation_lock, EVAL_SHA)
    families = family_index(raw)
    if args.action == "build":
        profiles = {int(layer): (Path(profile), Path(prior)) for layer, profile, prior in args.profile}
        require(len(args.profile) == len(profiles) == len(LAYERS) and set(profiles) == set(LAYERS),
                "One fixed profile per layer is required")
        floors = {}
        for layer in LAYERS:
            layer_evidence = sizing["pilot_evidence_by_layer"][str(layer)]
            profile, prior = profiles[layer]
            bound(profile, layer_evidence["profile_sha256"])
            floors[layer] = floor_from_pilot(prior, layer_evidence, layer)
        args.out.mkdir(parents=True, exist_ok=True)
        for layer in LAYERS:
            layer_evidence = sizing["pilot_evidence_by_layer"][str(layer)]
            cases = tasks_for(layer, families, layer_evidence["same_preparation"])
            cases_sha = write(args.out / f"cases-L{layer}.json", cases)
            plan = build_plan(layer, families, sizing, proof_sha, args.deploy_relative, floors[layer], cases_sha)
            print(layer, write(args.out / f"manifest-L{layer}.json", plan))
    else:
        results, receipts = {}, {}
        for layer, terminal, plan in args.run:
            index = int(layer)
            require(index in LAYERS and index not in results, "Unexpected or duplicate E-02 layer result")
            results[index], receipts[index] = verified_rows(Path(terminal), Path(plan), index, families,
                                                           sizing["pilot_evidence_by_layer"][layer], args.evaluation_dir)
        completed = {layer for layer, receipt in receipts.items() if receipt["queue_status"] == "complete"}
        for layer in LAYERS:
            if layer not in receipts:
                receipts[layer] = {"queue_status": "missing", "missing_case_ids": list(families), "timeouts": []}
                results[layer] = {}
        print(json.dumps({"evaluation_manifest_sha256": EVAL_SHA, "sizing_sha256": SIZING_SHA,
                          "receipts": receipts, "metrics": recalculate(families, results, completed)},
                         indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
