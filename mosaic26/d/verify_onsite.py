"""Verify a sealed on-site Olala receipt without reading articles or token IDs."""
import argparse
import json
from pathlib import Path

from .freeze import recipe
from .onsite_eval import verify_release
from .summarize import read_run
from .weights import sha


def verify(args):
    approval, selection = verify_release(args.approval, args.selection, args.split_receipt)
    folder = args.results
    job_path = folder / "job.json"
    gpu_path = folder / "gpu.receipt.json"
    job = json.loads(job_path.read_bytes())
    gpu = json.loads(gpu_path.read_bytes())
    if (gpu["status"] != "passed" or gpu["returncode"] != 0 or gpu["manifest_sha256"] != sha(job_path)
            or job["inputs_sha256"]["selection.json"] != sha(args.selection)
            or job["inputs_sha256"]["approval.json"] != sha(args.approval)):
        raise ValueError("GPU receipt does not match the independently approved test")
    expected = {"test-plan.json", "test-freeze.json", "test-tokenization-receipt.json"}
    expected.update(f"{arm}.jsonl" for arm in selection["arms"])
    if set(gpu["outputs_sha256"]) != expected:
        raise ValueError("Unexpected output files in the operator receipt")
    for name, digest in gpu["outputs_sha256"].items():
        if sha(folder / name) != digest:
            raise ValueError(f"GPU result digest changed: {name}")
    plan_path = folder / "test-plan.json"
    freeze_path = folder / "test-freeze.json"
    plan = json.loads(plan_path.read_bytes())
    freeze = json.loads(freeze_path.read_bytes())
    emitted = json.loads((folder / "test-tokenization-receipt.json").read_bytes())
    if (plan["split"] != "test" or plan["metric"] != selection["metric"]
            or freeze["selection_sha256"] != sha(args.selection) or freeze["plan_sha256"] != sha(plan_path)
            or freeze["code_sha256"] != selection["code_sha256"]
            or freeze["documents_sha256"] != plan["documents_sha256"]
            or emitted["tokenized_sha256"] != plan["documents_sha256"]
            or emitted["approval_sha256"] != sha(args.approval)
            or emitted["source_sha256"] != approval["test"]["sha256"]
            or emitted["source_manifest_sha256"] != approval["test"]["manifest_sha256"]
            or emitted["tokenizer_sha256"] != selection["tokenizer_sha256"]
            or emitted["test_plan_sha256"] != sha(plan_path)
            or emitted["test_freeze_sha256"] != sha(freeze_path)):
        raise ValueError("Test source, tokenization, or evaluator binding differs")
    actual = {name: recipe(items) for name, items in plan["arms"].items()}
    if actual != selection["arms"]:
        raise ValueError("Physical test artifacts differ from the fixed selection")
    checks = job["read_only_inputs_sha256"]
    for specs in plan["arms"].values():
        for spec in specs:
            if checks.get(spec["artifact"]) != spec["sha256"]:
                raise ValueError(f"Missing read-only GPU verification for {spec['artifact']}")
    expected_labels = {f"d{i:02d}" for i in range(1, selection["test_documents"]+1)}
    outcomes = {}
    for arm in plan["arms"]:
        source = folder / f"{arm}.jsonl"
        meta, summary, docs, _ = read_run(source)
        if (meta["plan_sha256"] != sha(plan_path) or meta["documents_sha256"] != emitted["tokenized_sha256"]
                or meta["split"] != "test" or meta["arm"] != arm or not meta["tiled"]
                or summary["tokens"] != emitted["tokens"] or docs.keys() != expected_labels
                or any(count != 127 for count, _ in docs.values())):
            raise ValueError(f"Score rows are incomplete or not anonymized as planned: {arm}")
        outcomes[arm] = {"ppl": summary["ppl"], "nll_sum": summary["nll_sum"], "tokens": summary["tokens"]}
    return {"selection_sha256": sha(args.selection), "gpu_receipt_sha256": sha(gpu_path),
            "tokenized_sha256": emitted["tokenized_sha256"], "token_count": emitted["tokens"],
            "outcomes": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--split-receipt", type=Path, required=True)
    print(json.dumps(verify(parser.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
