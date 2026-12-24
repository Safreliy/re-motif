"""Verify Olala GPU calibration receipts and merge compatible candidate plans."""
import argparse
import json
from pathlib import Path

from .freeze import host_artifact, recipe, write
from .summarize import read_run
from .weights import sha


def read_bundle(bundle):
    folder = Path(bundle["receipt_dir"])
    host_root = bundle["host_root"].rstrip("/")
    source_path = Path(bundle["source_plan"])
    source_name = bundle.get("plan_item", "plan.json")
    source = json.loads(source_path.read_bytes())
    job_path = folder / "job.json"
    job = json.loads(job_path.read_bytes())
    receipt_path = folder / "gpu.receipt.json"
    receipt = json.loads(receipt_path.read_bytes())
    if (receipt["status"] != "passed" or receipt["returncode"] != 0
            or receipt["manifest_sha256"] != sha(job_path) or receipt["code_sha"] != job["code_sha"]
            or job["inputs_sha256"][source_name] != sha(source_path)):
        raise ValueError(f"GPU receipt differs from queued inputs: {folder}")
    if source["split"] == "test":
        frozen_path = Path(bundle["freeze"])
        frozen = json.loads(frozen_path.read_bytes())
        selected_path = Path(bundle["selection"])
        if (job["inputs_sha256"]["test-freeze.json"] != sha(frozen_path)
                or frozen["selection_sha256"] != sha(selected_path)
                or frozen["plan_sha256"] != sha(source_path)
                or frozen["documents_sha256"] != source["documents_sha256"]):
            raise ValueError(f"GPU test used a different freeze or selection: {folder}")
        for specs in source["arms"].values():
            for spec in specs:
                if job["read_only_inputs_sha256"].get(spec["artifact"]) != spec["sha256"]:
                    raise ValueError(f"Test artifact was not validated as read-only: {spec['artifact']}")
    output_hashes = receipt["outputs_sha256"]
    if "bound-plan.json" in output_hashes:
        plan_path = folder / "bound-plan.json"
        restored_path = folder / "restore-receipt.json"
        if (sha(plan_path) != output_hashes["bound-plan.json"]
                or sha(restored_path) != output_hashes["restore-receipt.json"]):
            raise ValueError(f"Unverified wire rebuild receipt: {folder}")
        restored = json.loads(restored_path.read_bytes())
        if (restored["input_plan_sha256"] != sha(source_path)
                or restored["bound_plan_sha256"] != sha(plan_path)):
            raise ValueError(f"Wire source plan differs from restored plan: {folder}")
    else:
        plan_path = source_path
        restored = None
    plan = json.loads(plan_path.read_bytes())
    for key in ("metric", "revision", "documents_sha256", "split", "executables_sha256"):
        if plan[key] != source[key]:
            raise ValueError(f"Wire rebuild changed {key} in {folder}")
    if plan["split"] not in ("cal", "historical_dev", "test") or plan["arms"].keys() != source["arms"].keys():
        raise ValueError(f"Invalid candidate set in {folder}")
    arms = {}
    evidence = {}
    for arm, specs in plan["arms"].items():
        original = source["arms"][arm]
        if len(specs) != len(original):
            raise ValueError(f"Changed patch lengths in {folder}")
        for wired, built in zip(original, specs, strict=True):
            if wired.get("recipe"):
                row = restored["artifacts"][wired["artifact"]]
                if (row["index_mismatches"] or row["recipe_sha256"] != wired["recipe_sha256"]
                        or row["artifact_sha256"] != built["sha256"]
                        or row["source_file_sha256"] != wired["sha256"]):
                    raise ValueError(f"Index parity or artifact identity failed in {folder}")
                wired = {**wired, "sha256": row["artifact_sha256"]}
            if recipe([wired]) != recipe([built]) or wired["artifact"] != built["artifact"]:
                raise ValueError(f"Restored patch recipe differs in {folder}")
        metrics_path = folder / f"{arm}.jsonl"
        if sha(metrics_path) != output_hashes[metrics_path.name]:
            raise ValueError(f"Metrics SHA differs for {metrics_path}")
        meta, totals, docs, memory = read_run(metrics_path)
        if (meta["plan_sha256"] != sha(plan_path) or meta["documents_sha256"] != plan["documents_sha256"]
                or meta["metric"] != plan["metric"] or meta["split"] != plan["split"]
                or meta["arm"] != arm):
            raise ValueError(f"Metrics were scored on unplanned inputs: {metrics_path}")
        if len(specs) and set(memory["patched_layers"]) != {spec["layer"] for spec in specs}:
            raise ValueError(f"Reported layers differ from the planned patches: {metrics_path}")
        arms[arm] = [host_artifact(item, host_root) for item in specs]
        evidence[arm] = dict(path=str(metrics_path), sha256=output_hashes[metrics_path.name],
                             plan_sha256=meta["plan_sha256"], nll_sum=totals["nll_sum"],
                             tokens=totals["tokens"], ppl=totals["ppl"], patched=memory["patched_layers"],
                             patch_file_bytes=totals["patch_file_bytes"],
                             modeled_file_bytes=totals["modeled_file_bytes"])
        if arm == "native":
            baseline = docs
    return plan, arms, baseline, evidence


def merge(args):
    descriptors = json.loads(args.bundles.read_bytes())
    merged = None
    evidence = {}
    native = None
    for descriptor in descriptors:
        plan, arms, baseline, rows = read_bundle(descriptor)
        if merged is None:
            merged = {**plan, "arms": {}}
            native = baseline
        if (plan["split"] != merged["split"] or plan["documents_sha256"] != merged["documents_sha256"]
                or baseline != native):
            raise ValueError("Calibration plans did not score identical native documents and NLL")
        for arm, items in arms.items():
            name = descriptor.get("aliases", {}).get(arm, arm)
            if name in merged["arms"]:
                if name != "native":
                    raise ValueError(f"Repeated arm ID across packets: {name}")
                continue
            merged["arms"][name] = items
            evidence[name] = rows[arm]
    if merged is None:
        raise ValueError("No complete Olala GPU calibration packets")
    write(args.output, merged)
    write(args.evidence, evidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    merge(parser.parse_args())


if __name__ == "__main__":
    main()
