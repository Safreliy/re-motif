"""Summarize sealed B ABBA timing and parity without saving input or output text."""
import argparse
import json
from math import exp, log
from pathlib import Path
from statistics import median
import zipfile

from build_smoke import sha
from check_quality_profiles import token_sha


def summarize(staging, receipts):
    package, = staging.glob("B-FUSED-CONF-01-*.zip")
    with zipfile.ZipFile(package) as archive:
        [manifest] = [name for name in archive.namelist() if name.startswith("manifest-")]
        raw = archive.read(manifest)
    plan = json.loads(raw)
    terminal_raw = (receipts / "terminal.json").read_bytes()
    terminal = json.loads(terminal_raw)
    if terminal["plan_sha256"] != sha(raw) or terminal["package_id"] != plan["package_id"]:
        raise RuntimeError("Wrong B terminal binding")
    summary = {"package_id": plan["package_id"], "status": terminal["status"], "reason": terminal.get("reason"),
               "terminal_sha256": sha(terminal_raw), "planned_cases": len(plan["tasks"]),
               "missing": terminal["missing"], "timeout_s": plan["timeout_s"],
               "arm_timeout_s": plan["arm_timeout_s"], "stage": plan["stage"], "cases": []}
    worker = receipts / "worker.json"
    if worker.exists():
        summary["startup_wall_s"] = json.loads(worker.read_bytes())["startup_wall_s"]
    for index, digest in enumerate(terminal["receipts"]):
        path = receipts / f"case-{index:05d}.json"
        record_raw = path.read_bytes()
        record = json.loads(record_raw)
        row, expected = record["row"], plan["tasks"][index]
        if (sha(record_raw) != digest or sha(raw) != record["plan_sha256"] or
                (row["case_id"], row["input_sha256"]) != (expected["case_id"], expected["input_sha256"])):
            raise RuntimeError("Unbound B case receipt")
        arms = row["observed_arms"]
        if [a["arm"] for a in arms] != expected["order"][:len(arms)]:
            raise RuntimeError("Changed ABBA arm order")
        if any(len(arm["output_ids"]) != arm["tokens"] or
               token_sha(arm["output_ids"]) != arm["output_token_sha256"] for arm in arms):
            raise RuntimeError("Invalid B output integrity")
        exact = len(arms) == 4 and len({(a["output_token_sha256"], a["stop"]) for a in arms}) == 1
        if exact != row["token_match"] and row["stop"] not in {"timeout", "oom"}:
            raise RuntimeError("B parity claim disagrees with all completed arms")
        timing_keys = ("arm", "ttft_s", "decode_s", "wall_s", "tokens", "stop", "terminal_eos_id",
                       "gpu_energy_j", "output_token_sha256", "peak_allocated_bytes", "peak_reserved_bytes")
        case = {"case_id": row["case_id"], "input_sha256": row["input_sha256"], "case_sha256": digest,
                "status": row["stop"], "stop_detail": row["stop_detail"], "output_ids_exact": exact,
                "wall_s": row["wall_s"], "observed_real_eos": row["observed_real_eos"],
                "arms": [{key: arm.get(key) for key in timing_keys} for arm in arms]}
        if exact and row["token_match"]:
            target = [a for a in arms if a["arm"] == "target"]
            fused = [a for a in arms if a["arm"] == "fused"]
            if all(a["decode_s"] > 0 for a in arms):
                case["geometric_paired_decode_delta"] = exp(
                    (sum(log(a["decode_s"]) for a in target) - sum(log(a["decode_s"]) for a in fused)) / 2
                ) - 1
            case["ttft_median_ratio"] = median(a["ttft_s"] for a in fused) / median(a["ttft_s"] for a in target)
        summary["cases"].append(case)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("staging", type=Path)
    parser.add_argument("receipts", type=Path)
    opt = parser.parse_args()
    print(json.dumps(summarize(opt.staging, opt.receipts), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
