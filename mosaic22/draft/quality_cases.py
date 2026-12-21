"""Bind open Q token IDs to exact generation limits without reading labels."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

CAPS = {"sql": 128, "python": 64, "documents": 64}


def build(raw, expected_sha, domain, arm, checkpoint=None):
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("Open case manifest digest differs")
    if arm not in {"target", "suffix", "forced_reject"} and not checkpoint:
        raise ValueError("Draft checkpoint digest required")
    selected = []
    for line in raw.splitlines():
        case = json.loads(line)
        if not case["case_id"].startswith(f"open-{domain}-"):
            continue
        ids = case["input_ids"]
        digest = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
        if digest != case["input_sha256"] or not ids:
            raise ValueError("Open quality token digest differs")
        selected.append({**case, "open": True, "arm": arm, "real_eos": True,
                         "steps": CAPS[domain] - 1, "timeout_s": 85,
                         "mode": "generation" if arm == "target" else "paired_probe",
                         "checkpoint_sha256": checkpoint})
    if len(selected) != 3 or len({s["case_id"] for s in selected}) != 3:
        raise ValueError("Expected three open quality families")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--requests-sha256", required=True)
    parser.add_argument("--domain", choices=CAPS, required=True)
    parser.add_argument("--arm", choices=("target", "suffix", "forced_reject", "shared", "private_copy", "no_bank"),
                        required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = build(args.requests.read_bytes(), args.requests_sha256, args.domain,
                  args.arm, args.checkpoint_sha256)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(cases, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
