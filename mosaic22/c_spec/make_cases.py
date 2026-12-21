"""Generate bounded oracle cases for the already audited e605a0f worker."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

P02_SHA = "c8dd08357f8f438f33fdd2d0d11002fb754582f6c8ebca44fe088e754886d26a"


def build(raw):
    if hashlib.sha256(raw).hexdigest() != P02_SHA:
        raise ValueError("Unexpected audited P02 payload")
    ids = json.loads(raw)["ids"][:256]
    if len(ids) != 256 or any(type(i) is not int for i in ids):
        raise ValueError("Bad prompt tokens")
    digest = hashlib.sha256(struct.pack("<256I", *ids)).hexdigest()
    return [
        {"case_id": f"C/oracle/P02/k{k}", "input_sha256": digest, "open": True,
         "mode": "paired_probe", "pilot_id": "P02", "context": 256, "arm": "oracle",
         "k": k, "steps": 16, "timeout_s": 85, "warmup": True}
        for k in (1, 2, 3, 4, 8)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p02", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(build(args.p02.read_bytes()), out, ensure_ascii=False, indent=2)
        out.write("\n")
    print(hashlib.sha256(args.out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
