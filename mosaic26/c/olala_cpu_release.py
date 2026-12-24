"""Bind independent CPU Olala evidence before constructing any test windows."""
import argparse
import hashlib
import json
from pathlib import Path, PureWindowsPath


SCHEMA = "mosaic26-olala-cpu-release-v1"
CANONICAL_SCHEMA = "mosaic26-olala-canonical-codec-v1"
EVIDENCE = {
    "cpu_grouped_dev", "cpu_cal_native", "cpu_cal_a", "cpu_head_72", "cpu_eta", "cpu_slot",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def native_inventory(manifest, windows, local, root):
    inventory = {}
    for spec in manifest["patches"]:
        name = spec["filename"]
        gpu, cpu = windows["results"][name], local["results"][name]
        if (name in inventory or Path(name).name != name
                or spec["windows_sha256"] != gpu["physical_sha256"]
                or spec["recipe_sha256"] != gpu["recipe_sha256"]
                or any(cpu[key] != gpu[key] for key in ("windows_sha256", "recipe_sha256", "canonical_sha256",
                                                       "tensors", "tensor_bytes"))
                or sha(root / name) != cpu["physical_sha256"]):
            raise ValueError(f"Local canonical archive differs from approved weights: {name}")
        inventory[name] = {"archive_sha256": cpu["physical_sha256"], "windows_archive_sha256": gpu["physical_sha256"],
                           "recipe_sha256": gpu["recipe_sha256"], "canonical_sha256": gpu["canonical_sha256"]}
    if len(inventory) != 21 or set(inventory) != windows["results"].keys() or set(inventory) != local["results"].keys():
        raise ValueError("Canonical receipts must cover exactly 21 native archives")
    return inventory


def a_inventory(selection, plan, root):
    inventory = {}
    for arm, recipe in selection["arms"].items():
        specs = plan["arms"][arm]
        for expected, found in zip(recipe, specs, strict=True):
            name = PureWindowsPath(found["artifact"]).name
            if ({key: value for key, value in found.items() if key != "artifact"} != expected
                    or sha(root / name) != expected["sha256"]):
                raise ValueError(f"A archive differs from the approved recipe: {name}")
            inventory[name] = {"archive_sha256": expected["sha256"]}
    if len(inventory) != 9:
        raise ValueError("The Olala A inventory must contain nine exact archives")
    return inventory


def prepare(config, base):
    paths = {key: base / value for key, value in config["paths"].items()}
    approval = load(paths["c_approval"])
    native, a = (load(paths[key]) for key in ("native_selection", "a_selection"))
    selections = {key + "_sha256": sha(paths[key]) for key in ("native_selection", "a_selection", "c_approval")}
    for key in ("native_selection_sha256", "a_selection_sha256"):
        if selections[key] != approval[key]:
            raise ValueError(f"Original GPU selection differs from the independent approval: {key}")
    if sha(paths["split_receipt"]) != approval["split_receipt_sha256"]:
        raise ValueError("Olala source split receipt differs from the independent approval")
    test = load(paths["split_receipt"])["splits"]["test"]
    if test != approval["test"] or test["documents"] != 24:
        raise ValueError("Sealed test geometry or source SHA mismatch")
    tokenizer = sha(paths["tokenizer"])
    if tokenizer != native["tokenizer_sha256"] or tokenizer != a["tokenizer_sha256"]:
        raise ValueError("Tokenizer differs from the original selections")

    canonical = {key + "_sha256": sha(paths[key]) for key in ("canonical_manifest", "windows_receipt", "local_receipt")}
    manifest, windows, local = (load(paths[key]) for key in ("canonical_manifest", "windows_receipt", "local_receipt"))
    if (any(record["schema"] != CANONICAL_SCHEMA for record in (manifest, windows, local))
            or manifest["native_selection_sha256"] != selections["native_selection_sha256"]
            or manifest["approval_sha256"] != selections["c_approval_sha256"]
            or windows["manifest_sha256"] != canonical["canonical_manifest_sha256"]
            or local["manifest_sha256"] != canonical["canonical_manifest_sha256"]
            or (windows["side"], local["side"]) != ("windows", "reconstructed")):
        raise ValueError("Canonical manifests disagree with the original Olala approvals")
    plans = {family: sha(paths[f"{family}_registered_plan"]) for family in ("native", "a")}
    if plans != {"native": native["cal_plan_sha256"], "a": a["cal_plan_sha256"]}:
        raise ValueError("Original CUDA calibration plans differ from the approved selections")
    inventory = {"native": native_inventory(manifest, windows, local, paths["native_root"]),
                 "a": a_inventory(a, load(paths["a_registered_plan"]), paths["a_root"])}
    selected_native = {spec["sha256"] for recipe in native["arms"].values() for spec in recipe}
    if selected_native != {record["windows_archive_sha256"] for record in inventory["native"].values()}:
        raise ValueError("Native inventory differs from the approved condition recipes")

    arm_order = [*native["arms"], *(arm for arm in a["arms"] if arm != "native")]
    if len(arm_order) != 22 or len(set(arm_order)) != 22 or native["arms"]["native"] or a["arms"]["native"]:
        raise ValueError("Olala CPU plan must preserve the 22 distinct approved conditions")
    evidence = {key: base / filename for key, filename in config["evidence"].items()}
    if evidence.keys() != EVIDENCE:
        raise ValueError("Missing or unknown CPU readiness evidence")
    for key in ("cpu_cal_native", "cpu_cal_a"):
        cal = load(evidence[key])
        if cal["split"] != "cal" or cal["documents_sha256"] != approval["cal_windows_sha256"]:
            raise ValueError(f"Calibration evidence uses a different Olala panel: {key}")
    head = load(evidence["cpu_head_72"])
    if head["split"] != "cal" or not head["exact_nll"] or head["document_pairs"] != 72:
        raise ValueError("The independent CPU head check must match all 72 calibration scores")
    code = {name: sha(paths["code_root"] / name) for name in config["code"]}
    if "expected_code_sha256" in config and code != config["expected_code_sha256"]:
        raise ValueError("CPU code differs from the independently verified CLI description")
    if code["mosaic26/d/documents.py"] != approval["tokenizer_script_sha256"]:
        raise ValueError("Tokenizer code differs from the original approval")
    runtime = config["execution"]
    grouped = load(evidence["cpu_grouped_dev"])
    if (runtime["backend"], runtime["tiled"], runtime["tile"], runtime["threads"], runtime["interop_threads"],
            runtime["metric"]) != ("cpu", True, 64, 2, 1, "nll_target_tokens_v1"):
        raise ValueError("CPU execution mode differs from the calibrated configuration")
    if (runtime["torch"] != grouped["runtime"] or runtime["model_header_sha256"] != native["header_sha256"]
            or runtime["model_header_sha256"] != a["header_sha256"] or not grouped["exact_hidden_nll_and_route_totals"]):
        raise ValueError("The approved CPU model or runtime differs from the grouped dev verification")
    if load(evidence["cpu_slot"])["status"] != "agreed":
        raise ValueError("The local CPU execution window must be coordinated before release")
    decision = load(paths["decision"])
    if decision["status"] != "approved_local_cpu" or not decision["reference"]:
        raise ValueError("An explicit local CPU mode decision is required for the release")
    release = {"schema": SCHEMA, "status": decision["status"], "operator": "C", "execution": runtime,
               "selections": {"native_sha256": selections["native_selection_sha256"],
                              "a_sha256": selections["a_selection_sha256"],
                              "c_approval_sha256": selections["c_approval_sha256"]},
               "canonical": {"manifest_sha256": canonical["canonical_manifest_sha256"],
                             "windows_receipt_sha256": canonical["windows_receipt_sha256"],
                             "local_receipt_sha256": canonical["local_receipt_sha256"]},
               "test": {"source_sha256": test["sha256"], "manifest_sha256": test["manifest_sha256"],
                        "split_receipt_sha256": approval["split_receipt_sha256"], "tokenizer_sha256": tokenizer,
                        "tokenizer_script_sha256": approval["tokenizer_script_sha256"], "documents": 24,
                        "prefix_tokens": 128, "score_from": 1, "targets": 3048},
               "original_cuda_cal_plan_sha256": plans,
               "code_sha256": code, "evidence_sha256": {key: sha(path) for key, path in evidence.items()},
               "decision_sha256": sha(paths["decision"]),
               "arm_order": arm_order}
    return release, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Inputs relative to this JSON file")
    parser.add_argument("output", type=Path, help="New local directory for the release and inventory")
    args = parser.parse_args()
    release, inventory = prepare(load(args.config), args.config.parent)
    args.output.mkdir(mode=0o700)
    inventory_path = args.output / "inventory.json"
    write(inventory_path, inventory)
    release["local_inventory_sha256"] = sha(inventory_path)
    release_path = args.output / "release.json"
    write(release_path, release)
    print(json.dumps({"release_sha256": sha(release_path), "local_inventory_sha256": sha(inventory_path)}))


if __name__ == "__main__":
    main()
