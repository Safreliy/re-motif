"""Freeze and preflight the S19 A–D holdout without loading evaluation data."""
import argparse
import json
from pathlib import Path

from a_inputs import INPUT_SHA, digest
from d_qwen import HERE, QWEN, protocol, read_payload, start
from d_train import select

PEERS = {
    "a": "dd8436f0178df783a952efe4841311dcb9b17bd02f8a303bf070a994d8a7f90b",
    "b": "4b27eff8a6d569df044e77bb014a5240dea07b2dd46fae99cb74ab5b369fb4a9",
    "c": "745727579760f5adb87185c90dde23023086c41a4c628e726bc52f0077dd43f7",
}
SHARED = HERE / "shared_lock.json"
LOCAL = HERE / "d_lock.json"
D_INPUTS = ("a_inputs.py", "d_protocol.json", "d_qwen.py", "d_train.py", "d_stats.py",
            "d_lock.py", "d_eval.py", "d_holdout.sh", "d_pilot.json", "d_pilot.jsonl.gz",
            "d_dev.json", "d_dev.jsonl.gz", "d_admission.json", "d_qwen_admission.json",
            "d_dev_summary.json", "d_replay_expected.json", "d_replay_check.json")
PEER_DEPENDENCIES = {
    "a": {"a_donors.json": "donor_manifest_sha256",
          "a_extension_plan.json": "dev_extension_plan_sha256"},
    "b": {"a_donors.json": "a_donors_sha256", "b_patches.json": "routes_sha256",
          "b_pilot.json": "pilot_sha256", "b_dev_docs.jsonl.gz": "dev_documents_sha256"},
    "c": {"b_patches.json": "b_patches_sha256", "c_summary.json": "dev_summary_sha256",
          "c_dev_docs.jsonl.gz": "dev_documents_sha256"},
}


def json_read(path):
    return json.loads(path.read_bytes())


def local_sha(name):
    if Path(name).name != name:
        raise ValueError("Invalid local dependency path")
    return digest((HERE / name).read_bytes())


def check_frozen_deps(files):
    for name, expected in files.items():
        if local_sha(name) != expected:
            raise ValueError(f"Frozen source dependency SHA mismatch: {name}")


def peer_locks():
    files = {}
    for arm, expected in PEERS.items():
        name = f"{arm}_lock.json"
        raw = (HERE / name).read_bytes()
        if digest(raw) != expected:
            raise ValueError(f"Peer lock differs from the handoff: {arm}")
        files[arm] = json.loads(raw)
        if files[arm]["input_sha256"] != INPUT_SHA:
            raise ValueError(f"Peer lock S19 input mismatch: {arm}")
        check_frozen_deps(files[arm]["eval_source_sha256"])
        check_frozen_deps({f"{arm}_protocol.json": files[arm]["protocol_sha256"]})
        check_frozen_deps({name: files[arm][field] for name, field in PEER_DEPENDENCIES[arm].items()})
    if files["c"]["b_lock_sha256"] != PEERS["b"]:
        raise ValueError("C uses a different B lock")
    # The persistent C receipt embeds the historical fit before timing-dependent replays.
    fit = json_read(HERE / "c_summary.json")["fit"]
    fit.pop("pilot_train_only_fit")
    fit_raw = (json.dumps(fit, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if digest(fit_raw) != files["c"]["fit_receipt_sha256"]:
        raise ValueError("C historical fit receipt SHA mismatch")
    return files


def packages(value):
    if isinstance(value, dict):
        if {"scratch_relative_path", "bytes", "sha256"}.issubset(value):
            yield value
        else:
            for item in value.values():
                yield from packages(item)
    elif isinstance(value, list):
        for item in value:
            yield from packages(item)


def verify_packages(scratch, value):
    seen = {}
    for ref in packages(value):
        name = ref["scratch_relative_path"]
        identity = ref["bytes"], ref["sha256"]
        if name in seen:
            if seen[name] != identity:
                raise ValueError(f"Conflicting frozen package identity: {name}")
        else:
            read_payload(scratch, ref)
            seen[name] = identity
    return len(seen)


def check_outputs_clear(scratch):
    for arm in (*PEERS, "d"):
        path = HERE / f"{arm}_holdout.json"
        if path.exists() or path.with_suffix(".jsonl.gz").exists():
            raise FileExistsError(f"Holdout output already exists for {arm}")
        if any(scratch.glob(f"s19-{arm}-holdout-*")):
            raise FileExistsError(f"Holdout already started for {arm}")


def write_exclusive(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def validate_d(dev, cfg):
    if dev["mode"] != "main" or not dev["untouched_hashes_exact"] or not dev["native_restoration_exact"]:
        raise ValueError("Missing main D invariants")
    if dev["documents_sha256"] != local_sha("d_dev.jsonl.gz") or dev["protocol_sha256"] != local_sha("d_protocol.json"):
        raise ValueError("D dev receipt inputs mismatched")
    expected = {(seed, method, setting, step) for seed in cfg["seeds"]
                for method, settings in cfg["lr_grid"].items() for setting in range(len(settings))
                for step in cfg["checkpoints_updates"]}
    archived = {(r["seed"], r["method"], r["setting"], r["update"]) for r in dev["checkpoints"]}
    if archived != expected or len(dev["checkpoints"]) != len(expected):
        raise ValueError("Incomplete or duplicated D comparison grid")
    paired = {}
    for row in dev["checkpoints"]:
        key = row["seed"], row["update"]
        paired.setdefault(key, set()).add((row["targets"], row["unique_targets"], row["batch_sha256"]))
        if not all(row[k] is True for k in ("initial_logits_exact", "roundtrip_logits_exact",
                                            "roundtrip_payload_exact", "base_return_logits_exact")):
            raise ValueError("D patch invariant missing")
    if any(len(together) != 1 for together in paired.values()):
        raise ValueError("D training tokens differ across paired cells")
    selected = select(dev["checkpoints"], cfg)
    if selected != dev["selected"]:
        raise ValueError("D selection cannot be reproduced from its dev receipt")
    selected_keys = {key for seed in selected.values() for series, rows in seed.items()
                     if series != "time_cap_s" for key in rows.values()}
    rows = {item["key"]: {k: v for k, v in item.items() if k != "scores"}
            for item in dev["checkpoints"] if item["key"] in selected_keys}
    return selected, rows


def authorize(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError("Shared S19 lock SHA mismatch")
    common = json.loads(raw)
    if common.get("frozen_for_single_eval") is not True or common.get("input_sha256") != INPUT_SHA:
        raise ValueError("D requires the final common S19 lock")
    for name, value in PEERS.items():
        if common.get(f"{name}_lock_sha256") != value:
            raise ValueError(f"Shared lock does not bind the handed-off {name} lock")
    source = LOCAL.read_bytes()
    if common.get("d_lock_sha256") != digest(source):
        raise ValueError("Shared lock does not bind D")
    frozen = json.loads(source)
    expected_model = protocol()["model_sha256"]
    if (frozen["input_sha256"] != INPUT_SHA or frozen["qwen_hashes"] != expected_model
            or common.get("qwen_sha256") != expected_model):
        raise ValueError("D lock inputs mismatch")
    check_frozen_deps(frozen["source_sha256"])
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "preflight"))
    parser.add_argument("--sha")
    args = parser.parse_args()
    cfg = protocol()
    scratch, slot = start(cfg)
    from runtime_s17 import sha

    peer = peer_locks()
    for name, expected in cfg["model_sha256"].items():
        if sha(QWEN / name) != expected:
            raise ValueError(f"Pinned Qwen file differs before holdout: {name}")
    check_outputs_clear(scratch)
    verified = {arm: verify_packages(scratch, locked) for arm, locked in peer.items()}
    if args.mode == "preflight":
        frozen = authorize(SHARED, args.sha)
        verified["d"] = verify_packages(scratch, frozen)
        print(json.dumps({"shared_lock_sha256": args.sha, "verified_packages": verified,
                          "opened_holdout": False, "slot": slot}), flush=True)
        return

    if SHARED.exists() or LOCAL.exists():
        raise FileExistsError("A D or common lock already exists")
    if args.sha is not None:
        parser.error("--sha is only for preflight")
    dev = json_read(HERE / "d_dev.json")
    selected, rows = validate_d(dev, cfg)
    frozen = {
        "input_sha256": INPUT_SHA, "qwen_hashes": cfg["model_sha256"],
        "source_sha256": {name: local_sha(name) for name in D_INPUTS},
        "bank": dev["bank"], "protocol": cfg, "selected": selected,
        "native_rows_sha256": dev["native_rows_sha256"],
        "untouched_tensors_fingerprint": dev["untouched_tensors_fingerprint"],
        "models": rows,
        "criteria": {"positions": cfg["position_selection"], "clock": cfg["time_selection"],
                     "dev_exploratory": "Lowest PG SQL dev NLL across predeclared positions. Same tie rule."},
    }
    verified["d"] = verify_packages(scratch, frozen)
    write_exclusive(LOCAL, frozen)
    common = {"frozen_for_single_eval": True, "input_sha256": INPUT_SHA,
              **{f"{key}_lock_sha256": value for key, value in PEERS.items()},
              "d_lock_sha256": sha(LOCAL), "qwen_sha256": cfg["model_sha256"],
              "holdout_plan": "Run A, B, C and D once, serially in the S8 CPU slot and this ORCH_RUN_ID.",
              "evaluation_command": "bash s19/d_holdout.sh",
              "preflight_verified_packages": verified}
    write_exclusive(SHARED, common)
    print(json.dumps({"shared_lock_sha256": sha(SHARED), **common}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
