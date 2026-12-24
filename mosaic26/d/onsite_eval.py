"""Tokenize and score sealed Olala holdout inputs only on the operator host."""
import argparse
import json
import shutil
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from .documents import TOKENIZER_SHA, tokenize
from .freeze import bind, write
from .weights import sha


def verify_release(approval_path, selection_path, split_receipt):
    approval = json.loads(approval_path.read_bytes())
    selection = json.loads(selection_path.read_bytes())
    selection_sha = sha(selection_path)
    kind, = [name for name in ("native", "a")
             if approval[f"{name}_selection_sha256"] == selection_sha]
    test = approval["test"]
    if (sha(split_receipt) != approval["split_receipt_sha256"]
            or approval["split_receipt_sha256"] != selection["source_split_sha256"]
            or test["sha256"] != selection["test_source_sha256"]
            or test["manifest_sha256"] != selection["test_manifest_sha256"]
            or test["documents"] != selection["test_documents"]
            or set(approval["approved_arms"][kind]) != set(selection["arms"])):
        raise ValueError("The independent release does not authorize this frozen corpus and plan")
    if kind == "native" and (approval["code_sha256"] != selection["code_sha256"]
                             or approval["native_cal_registered_plan_sha256"] != selection["cal_plan_sha256"]):
        raise ValueError("Native implementation differs from the independent release")
    return approval, selection


def export_scores(private, public, aliases):
    with public.with_suffix(".tmp").open("w", encoding="utf-8", newline="\n") as output:
        for line in private.read_bytes().splitlines():
            row = json.loads(line)
            if "doc_id" in row:
                row["doc_id"] = aliases[row["doc_id"]]
            if "routes_by_document" in row:
                row["routes_by_document"] = {aliases[doc]: counts
                                             for doc, counts in row["routes_by_document"].items()}
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=output)
    staging = public.with_suffix(".tmp")
    if public.exists():
        if sha(public) != sha(staging):
            raise ValueError(f"An existing operator result disagrees with the local score: {public}")
        staging.unlink()
    else:
        staging.replace(public)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--approval-sha", required=True)
    parser.add_argument("--selection-sha", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    approval = Path("approval.json")
    selection_path = Path("selection.json")
    if sha(approval) != args.approval_sha or sha(selection_path) != args.selection_sha:
        raise ValueError("The independent approval or selection differs from the staged SHA")
    approved, selection = verify_release(approval, selection_path, Path("split-receipt.json"))
    if sha(Path("mosaic26/d/documents.py")) != approved["tokenizer_script_sha256"]:
        raise ValueError("Tokenizer program differs from the independent release")
    frozen = json.loads(Path("analysis-lock.json").read_bytes())
    for file in ("mosaic26/d/documents.py", "mosaic26/d/freeze.py"):
        if sha(Path(file)) != frozen["files_sha256"][file]:
            raise ValueError(f"Analysis SHA differs for {file}")
    source = args.test_root / "test.bin"
    manifest = args.test_root / "test.json"
    if sha(source) != selection["test_source_sha256"] or sha(manifest) != selection["test_manifest_sha256"]:
        raise ValueError("On-site corpus differs from the independently sealed source")
    tokenizer = args.model / "tokenizer.json"
    if sha(tokenizer) != TOKENIZER_SHA or selection["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("On-site tokenizer differs from the selection")

    # The private token windows remain in this operator directory and are never results.
    windows = Path(".sealed-test-windows.json")
    plan = Path("test-plan.json")
    freeze = Path("test-freeze.json")
    receipt = Path("test-tokenization-receipt.json")
    if not all(file.exists() for file in (windows, plan, freeze, receipt)):
        if any(file.exists() for file in (windows, plan, freeze, receipt)):
            raise FileExistsError("Partial preparation requires a clean retry directory")
        tokenize(SimpleNamespace(tokenizer=tokenizer, text=source, manifest=manifest,
                                 receipt=Path("split-receipt.json"), split="test",
                                 approved_selection=selection_path, output=windows))
        bind(SimpleNamespace(selection=selection_path, approved_selection_sha=args.selection_sha,
                             cal_plan=Path("registered-cal-plan.json"), documents=windows,
                             output=plan, freeze=freeze, host_cal_dir=None))
        scored = json.loads(windows.read_bytes())["windows"]
        write(receipt, dict(approval_sha256=args.approval_sha, selection_sha256=args.selection_sha,
                            tokenized_sha256=sha(windows), source_sha256=sha(source),
                            source_manifest_sha256=sha(manifest), tokenizer_sha256=sha(tokenizer),
                            test_plan_sha256=sha(plan), test_freeze_sha256=sha(freeze),
                            documents=len({window["doc_id"] for window in scored}),
                            document_labels="d01 through d24 in frozen manifest order",
                            windows=len(scored), tokens=sum(len(window["tokens"])-window["score_from"]
                                                           for window in scored)))
    sealed = json.loads(receipt.read_bytes())
    if (sealed["approval_sha256"] != args.approval_sha or sealed["selection_sha256"] != args.selection_sha
            or sealed["tokenized_sha256"] != sha(windows) or sealed["test_plan_sha256"] != sha(plan)
            or sealed["test_freeze_sha256"] != sha(freeze)):
        raise ValueError("Existing on-site preparation differs from the sealed inputs")
    private = Path(".sealed-scores")
    private.mkdir(exist_ok=True)
    private_plan = private / plan.name
    if not private_plan.exists():
        shutil.copyfile(plan, private_plan)
    if sha(private_plan) != sha(plan):
        raise ValueError("Private scoring plan differs from the sealed plan")
    subprocess.run([sys.executable, "-B", "-m", "mosaic26.d.packet", str(private_plan), str(windows),
                    "--freeze", str(freeze), "--model", str(args.model), "--ranges", str(args.ranges),
                    "--device", args.device], check=True)
    docs = json.loads(windows.read_bytes())["windows"]
    unique = dict.fromkeys(item["doc_id"] for item in docs)
    aliases = {doc: f"d{i:02d}" for i, doc in enumerate(unique, start=1)}
    for arm in selection["arms"]:
        name = f"{arm}.jsonl"
        export_scores(private / name, Path(name), aliases)



if __name__ == "__main__":
    main()
