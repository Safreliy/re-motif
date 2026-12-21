"""Verify the frozen open S manifests and all model-side case receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(archive_path, mirror):
    model_summary = {}
    with zipfile.ZipFile(archive_path) as archive:
        for arm in ("shared2001", "dp6"):
            name = f"manifest-{arm}.json"
            plan_raw = archive.read(name)
            plan = json.loads(plan_raw)
            run = mirror / arm
            terminal_raw = (run / "terminal.json").read_bytes()
            terminal = json.loads(terminal_raw)
            if (terminal["plan_sha256"], terminal["package_id"], terminal["status"]) != (
                    sha(plan_raw), plan["package_id"], "complete"):
                raise RuntimeError(f"S terminal binding failed: {arm}")
            if terminal["missing"] or len(terminal["receipts"]) != 30:
                raise RuntimeError(f"Incomplete S arm: {arm}")
            rows = []
            for index, (case, expected) in enumerate(zip(
                plan["tasks"], terminal["receipts"], strict=True
            )):
                raw = (run / f"case-{index:05d}.json").read_bytes()
                if sha(raw) != expected:
                    raise RuntimeError(f"Receipt SHA changed: {arm} {index}")
                receipt = json.loads(raw)
                row = receipt["row"]
                if (receipt["plan_sha256"] != sha(plan_raw) or row["case_id"] != case["case_id"]
                        or row["input_sha256"] != case["input_sha256"]
                        or row["token_sha256"] != case["input_sha256"] or row["stop"] != "fixed"
                        or row["token_match"] is not True or row["field_mismatches"]):
                    raise RuntimeError(f"Open comparison failed: {arm} {index}")
                rows.append(row)
            nll = [row for row in rows if row["stage"] == "dev"]
            b1 = [row for row in rows if row["stage"] == "tasks_dev"]
            if (len(nll), len(b1)) != (18, 12):
                raise RuntimeError("Unexpected NLL or logits count")
            if any(not (0 <= row["delta"] <= 0.00006103515625) for row in nll) or any(
                row["delta"] != 0 for row in b1
            ):
                raise RuntimeError("Comparison tolerance exceeded")
            info = json.loads((run / "worker.json").read_bytes())
            model_summary[arm] = {
                "plan_sha256": sha(plan_raw), "terminal_sha256": sha(terminal_raw),
                "nll_examples": len(nll), "four_logit_examples": len(b1),
                "nll_max_abs_delta": max(row["delta"] for row in nll),
                "logit_max_abs_delta": max(row["delta"] for row in b1),
                "timeouts": 0, "matched_tokens_and_reference": len(rows),
                "startup_wall_s": info["startup_wall_s"],
                "median_case_wall_s": statistics.median(row["wall_s"] for row in rows),
            }
    return {"package": archive_path.stem, "archive_sha256": sha(archive_path.read_bytes()),
            "status": "pass", "arms": model_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    summary = verify(args.archive, args.mirror)
    raw = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    args.report.write_text(raw, encoding="utf-8")
    print(raw, end="")


if __name__ == "__main__":
    main()
