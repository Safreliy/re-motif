"""Recalculate the Q schedule and verify both source and output digests without retaining text."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile

from guard import early_reject


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def token_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def summarize(stage, staging, mirror):
    build = json.loads((staging / "build.json").read_bytes())
    summary = {"stage": stage, "scope": "Open matched Q timing and stops, excluding short from quality",
               "short_counted_as_quality": False, "arms": {}}
    package, = staging.glob("Q-OPEN-*.zip")
    with zipfile.ZipFile(package) as archive:
        for name in sorted(p for p in build if p.startswith("manifest-") and p.endswith(".json")):
            arm = name.removeprefix("manifest-").removesuffix(".json")
            plan_raw = archive.read(name)
            plan = json.loads(plan_raw)
            result = summary["arms"][arm] = {"plan_sha256": sha(plan_raw), "stage": plan["stage"]}
            run = mirror / arm
            path = run / "terminal.json"
            if not path.exists():
                result["status"] = "unavailable"
                result["missing"] = [t["case_id"] for t in plan["tasks"]]
                continue
            terminal_raw = path.read_bytes()
            terminal = json.loads(terminal_raw)
            if (terminal["plan_sha256"] != result["plan_sha256"]
                    or terminal["package_id"] != plan["package_id"]):
                raise RuntimeError(f"Unbound quality terminal for {arm}")
            result.update(status=terminal["status"], reason=terminal.get("reason"),
                          missing=terminal["missing"], timeouts=terminal["timeouts"],
                          terminal_sha256=sha(terminal_raw), cases=[])
            for index, digest in enumerate(terminal["receipts"]):
                data = (run / f"case-{index:05d}.json").read_bytes()
                if digest != sha(data):
                    raise RuntimeError(f"Unbound quality case record for {arm}")
                rec = json.loads(data)
                row, case = rec["row"], plan["tasks"][index]
                if (rec["plan_sha256"] != result["plan_sha256"]
                        or row["input_sha256"] != case["input_sha256"] or row["case_id"] != case["case_id"]):
                    raise RuntimeError(f"Case identity changed for {arm}")
                if "output_ids" in row and token_sha(row["output_ids"]) != row["output_token_sha256"]:
                    raise RuntimeError(f"Generated token hash is inconsistent for {arm}")
                if stage == "nll" and (row["stop"] != "fixed" or row["tokens"] != case["scored_tokens"]
                                       or row["output_token_sha256"] != case["target_token_sha256"]):
                    raise RuntimeError(f"Answer score is not bound to the committed tokens for {arm}")
                safe = {key: row.get(key) for key in ("case_id", "input_sha256", "stop", "tokens",
                                                     "elapsed_s", "wall_s", "ttft_s", "decode_s",
                                                     "terminal_eos_id", "output_token_sha256")}
                if stage == "nll":
                    safe["nll_sum"] = row["nll_sum"]
                safe["case_sha256"] = digest
                result["cases"].append(safe)
                if stage == "short" and terminal["status"] == "complete":
                    timing = {**row, "elapsed_s": max(row["elapsed_s"], row["wall_s"])}
                    result["optimistic_one_full_case_s"] = early_reject(
                        timing, required_tokens=plan["required_tokens"], timeout_s=plan["timeout_s"],
                        remaining_s=plan["series_s"], tasks=1,
                    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("short", "pilot", "nll"), required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--mirror", type=Path, required=True)
    opt = parser.parse_args()
    print(json.dumps(summarize(opt.stage, opt.staging, opt.mirror), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
