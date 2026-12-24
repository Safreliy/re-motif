"""Freeze Olala selection and bind the independently reviewed test inputs."""
import argparse
import json
from pathlib import Path, PureWindowsPath

from .documents import TOKENIZER_SHA
from .weights import HEADER_SHA, sha


METRIC = "nll_target_tokens_v1"


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write("\n")


def recipe(arm):
    return [dict(layer=spec["layer"], kind=spec["kind"], expert_ids=spec["expert_ids"],
                 sha256=spec["sha256"],
                 **({"factory": spec["factory"]} if "factory" in spec else {})) for spec in arm]


def selection(args):
    control = json.loads(args.choices.read_bytes())
    if not control.get("primary_contrast") or not control.get("contrast_table"):
        raise ValueError("Primary and secondary contrasts must be in the selection")
    independently_sealed = json.loads(args.split_receipt.read_bytes())
    calibration = json.loads(args.cal_plan.read_bytes())
    if calibration["split"] != "cal" or calibration["metric"] != METRIC:
        raise ValueError("Selection requires a calibrated plan")
    choices = control["arms"]
    if "native" not in choices or len(set(choices)) != len(choices):
        raise ValueError("Include native and list each test arm once")
    result = {
        "selection_version": 1, "metric": METRIC,
        "header_sha256": HEADER_SHA, "tokenizer_sha256": TOKENIZER_SHA,
        "cal_plan_sha256": sha(args.cal_plan),
        "cal_evidence_sha256": {file.as_posix(): sha(file) for file in args.cal_results},
        "source_split_sha256": sha(args.split_receipt),
        "test_source_sha256": independently_sealed["splits"]["test"]["sha256"],
        "test_manifest_sha256": independently_sealed["splits"]["test"]["manifest_sha256"],
        "test_documents": independently_sealed["splits"]["test"]["documents"],
        "arms": {name: recipe(calibration["arms"][name]) for name in choices},
        "candidate_rule": control["candidate_rule"],
        "primary_contrast": control["primary_contrast"], "contrast_table": control["contrast_table"],
        "code_sha256": calibration["executables_sha256"],
    }
    for item in ("calibration_table", "selected", "acceptable_cal_scope_found"):
        if item in control:
            result[item] = control[item]
    write(args.output, result)
    print(sha(args.output))


def host_artifact(spec, host_dir):
    artifact = spec["artifact"]
    if not host_dir or Path(artifact).is_absolute() or PureWindowsPath(artifact).is_absolute():
        return spec
    return {**spec, "artifact": f"{host_dir.rstrip('/')}/{artifact}"}


def bind(args):
    selected = json.loads(args.selection.read_bytes())
    if sha(args.selection) != args.approved_selection_sha:
        raise ValueError("Selection differs from the independent approval")
    plan = json.loads(args.cal_plan.read_bytes())
    if sha(args.cal_plan) != selected["cal_plan_sha256"]:
        raise ValueError("Calibration plan differs from the approved selection")
    documents = json.loads(args.documents.read_bytes())
    if (documents["split"] != "test" or documents["source_sha256"] != selected["test_source_sha256"]
            or documents["manifest_sha256"] != selected["test_manifest_sha256"]
            or documents["tokenizer_sha256"] != selected["tokenizer_sha256"]
            or len({w["doc_id"] for w in documents["windows"]}) != selected["test_documents"]):
        raise ValueError("Tokenized test does not implement the independently sealed inputs")
    arms = {}
    for name, approved in selected["arms"].items():
        specs = plan["arms"][name]
        if recipe(specs) != approved:
            raise ValueError(f"Unfrozen artifacts or recipe for {name}")
        arms[name] = [host_artifact(spec, args.host_cal_dir) for spec in specs]
    code = plan["executables_sha256"]
    expected = selected["code_sha256"]
    if code != expected:
        raise ValueError("Executable list differs from the pre-test selection")
    plan.update(split="test", arms=arms, documents_sha256=sha(args.documents))
    write(args.output, plan)
    write(args.freeze, {
        "selection_sha256": args.approved_selection_sha, "plan_sha256": sha(args.output),
        "documents_sha256": plan["documents_sha256"], "metric": METRIC,
        "header_sha256": HEADER_SHA, "code_sha256": code,
    })
    print(sha(args.freeze))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    select = sub.add_parser("selection")
    select.add_argument("--cal-plan", type=Path, required=True)
    select.add_argument("--cal-results", type=Path, nargs="+", required=True)
    select.add_argument("--split-receipt", type=Path, required=True)
    select.add_argument("--choices", type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    stage = sub.add_parser("bind")
    stage.add_argument("--selection", type=Path, required=True)
    stage.add_argument("--approved-selection-sha", required=True)
    stage.add_argument("--cal-plan", type=Path, required=True)
    stage.add_argument("--documents", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    stage.add_argument("--freeze", type=Path, required=True)
    stage.add_argument("--host-cal-dir", help="Reuse sealed artifacts from the operator's cal directory")
    args = parser.parse_args()
    (selection if args.action == "selection" else bind)(args)


if __name__ == "__main__":
    main()
