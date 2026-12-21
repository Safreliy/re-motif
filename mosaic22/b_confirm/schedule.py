"""Seal cyclic order of existing independently approved B main blocks."""
import argparse
import hashlib
import json
from pathlib import Path

from mosaic22.q_open.plan import write

CONTEXTS = (256, 2048, 8192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-receipt", type=Path, required=True)
    parser.add_argument("--size-sha256", required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.size_receipt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.size_sha256:
        raise ValueError("Approved size receipt fingerprint differs")
    size = json.loads(raw)
    n = size["selected_sources"]
    if size["status"] != "eligible" or not 6 <= n <= 12:
        raise ValueError("Independent B panel has not been admitted")
    blocks = []
    for ordinal in range(1, n + 1):
        rotation = (ordinal - 1) % len(CONTEXTS)
        for context in CONTEXTS[rotation:] + CONTEXTS[:rotation]:
            package = f"B-FUSED-CONF-01-fixed-{context}-main-B{ordinal:02d}"
            filename = package + ".json"
            payload = (args.manifests / filename).read_bytes()
            plan = json.loads(payload)
            case, = plan["tasks"]
            if (plan["package_id"] != package or plan["stage"] != "main" or plan["required_tokens"] != 129
                    or case["source"] != f"B{ordinal:02d}" or case["source_ordinal"] != ordinal
                    or len(case["input_ids"]) != context or plan["require_match"] is not True):
                raise ValueError("B main block is inconsistent with the cyclic schedule")
            blocks.append({"source": case["source"], "context": context,
                           "manifest": "plans/" + filename, "manifest_sha256": hashlib.sha256(payload).hexdigest()})
    print(write(args.out, {"id": "B-FUSED-CONF-01-cycle", "size_sha256": args.size_sha256,
                           "ordered_blocks": blocks}))


if __name__ == "__main__":
    main()
