"""Verify matched E-02 open pilot rows and report source-macro NLL and local error."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from queue_runner import preparation_sha256


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def summarize(root):
    run = root / "pilot"
    terminal_raw = (run / "terminal.json").read_bytes()
    terminal = json.loads(terminal_raw)
    manifest_raw = (root / "plans/manifest-pilot.json").read_bytes()
    plan = json.loads(manifest_raw)
    if terminal["status"] != "complete" or sha(manifest_raw) != terminal["plan_sha256"]:
        raise RuntimeError("The matched three-case pilot is incomplete or unbound")
    if len(terminal["receipts"]) != 3:
        raise RuntimeError("Expected three open independent evaluation cases")
    rows = []
    for index, digest in enumerate(terminal["receipts"]):
        raw = (run / f"case-{index:05d}.json").read_bytes()
        if sha(raw) != digest:
            raise RuntimeError("E-02 case receipt changed")
        row = json.loads(raw)["row"]
        case = plan["tasks"][index]
        if (row["stop"] != "fixed" or row["input_sha256"] != case["input_sha256"]
                or row["case_id"] != case["case_id"] or not row["token_match"]
                or row["tokens"] != 63 or preparation_sha256(row) != plan["preparation_sha256"]):
            raise RuntimeError("E-02 input, preparation or exact fixed length changed")
        rows.append(row)
    baseline = "q4_0_layer"
    arms = tuple(rows[0]["scores"])
    comparisons = {}
    for arm in arms:
        if any(row["scores"][arm]["tokens"] != row["tokens"] for row in rows):
            raise RuntimeError("E-02 comparison target count differs across arms")
        rates = [row["scores"][arm]["nll_sum"] / row["tokens"] for row in rows]
        shifts = [(row["scores"][arm]["nll_sum"] - row["scores"][baseline]["nll_sum"])
                  / row["tokens"] for row in rows]
        comparisons[arm] = {"nll_per_token_source_macro": mean(rates),
                            "nll_delta_vs_q4_0_source_macro": mean(shifts),
                            "nll_delta_per_source": shifts}
    mean_nmse = {arm: mean(row["nmse"][arm] for row in rows) for arm in rows[0]["nmse"]}
    prep = rows[0]["preparation"]
    return {
        "layer": rows[0]["layer"], "status": "complete", "sources": len(rows),
        "target_tokens": sum(row["tokens"] for row in rows),
        "terminal_sha256": sha(terminal_raw), "preparation_sha256": plan["preparation_sha256"],
        "comparisons": comparisons, "local_nmse_source_macro": mean_nmse,
        "shared_local_error_recovered": 1 - mean_nmse["shared"] / mean_nmse[baseline],
        "private_local_error_recovered": 1 - mean_nmse["private"] / mean_nmse[baseline],
        "equal_total_layer_bytes": prep["serialization"]["mixed_equal"]["layer_bytes"],
        "capture_and_encode_s": prep["capture_and_encode_s"], "training_s": prep["training_s"],
        "case_wall_s": [row["wall_s"] for row in rows],
        "startup_wall_s": json.loads((run / "worker.json").read_bytes())["startup_wall_s"],
        "max_case_reserved_bytes": max(row["peak_cuda_reserved"] for row in rows),
        "inference": "Three open sources, one per stratum. The stratified interval is uninformative. "
                     "Descriptive effects only; teacher-forced partial network, no native GGUF speed result.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    opt = parser.parse_args()
    print(json.dumps(summarize(opt.directory), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
