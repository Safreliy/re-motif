"""Build the bounded P01 diagnostic from pinned GPU receipts."""
import argparse
import hashlib
import json
from pathlib import Path
from mosaic22.model.runtime import token_sha

EXPECTED = {
    "fast_route": "439c0e8f175b929c12b44c710a4ad5110d02bd6c6d7ffbd13ecc59f440ed2ea7",
    "suffix": "3f234515e917b35289ed4b0c871ba059ee788c698bfc22c237f70c6c85a6d13a",
}
P01 = "aa8d3ac608753d8368c397a6fe3b2d20639f0d072bf9f0bbfb1d53d7b89cb042"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return sha(path)


def trace_binding(p01, fast_route, suffix):
    if sha(p01) != P01 or any(sha(p) != EXPECTED[k] for k, p in
                            (("fast_route", fast_route), ("suffix", suffix))):
        raise ValueError("Drift fixture file hashes changed")
    prompt = json.loads(p01.read_bytes())["ids"][:256]
    digest = token_sha(prompt)
    fast, suffix_trace = [json.loads(p.read_bytes())["row"] for p in (fast_route, suffix)]
    reference = fast["reference"]["output_ids"]
    suffix_output = suffix_trace["output_ids"]
    if (len(prompt) != 256 or fast["input_sha256"] != digest or suffix_trace["input_sha256"] != digest
            or reference != suffix_trace["reference"]["output_ids"] or len(reference) != 9
            or fast["output_ids"] != suffix_output or suffix_output[:-1] != reference[:-1]
            or reference[-1] != 49265 or suffix_output[-1] != 353
            or fast["output_token_sha256"] != token_sha(suffix_output)
            or suffix_trace["output_token_sha256"] != token_sha(suffix_output)):
        raise ValueError("Original cases no longer describe the same drift")
    return {"case_id": "P01-IDX8-DRIFT-01/diagnostic", "open": True, "input_ids": prompt,
            "input_sha256": digest, "frozen_output": reference, "frozen_output_token_sha256": token_sha(reference),
            "frozen_suffix": suffix_output, "frozen_suffix_token_sha256": token_sha(suffix_output),
            "frozen_accepted": suffix_trace["accepted_lengths"],
            "frozen_proposed": suffix_trace["proposal_lengths"], "prior_case_sha256": EXPECTED}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "dev", "p01", "fast-route", "suffix"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--startup-s", type=int, required=True)
    parser.add_argument("--series-s", type=int, required=True)
    args = parser.parse_args()
    if args.startup_s <= 0 or args.series_s < args.startup_s + 180:
        raise ValueError("Insufficient bounded budget")
    case = trace_binding(args.p01, args.fast_route, args.suffix)
    args.out.mkdir(parents=True, exist_ok=True)
    root = "E:/MosaicXXII"
    name = "P01-IDX8-DRIFT-01"
    cases = args.out / (name + ".cases.json")
    cases_sha = write(cases, [case])

    def stage(path):
        return f"{root}/plans/{path.name}"

    command = [
        "D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/c_spec/drift_worker.py",
        "--root", root, "--inputs", root + "/inputs/open-smoke", "--binding", stage(args.profile),
        "--binding-sha256", sha(args.profile), "--cases", stage(cases), "--cases-sha256", cases_sha,
        "--dev", stage(args.dev), "--dev-sha256", sha(args.dev)
    ]
    plan = {"stage": "bounded", "package_id": name, "profile_sha256": sha(args.profile),
            "protocol": f"plans/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
            "proof": f"plans/{args.proof.name}", "proof_sha256": sha(args.proof),
            "command": command, "tasks": [case], "mode": "fixed", "require_match": False,
            "timeout_s": 180, "startup_s": args.startup_s, "series_s": args.series_s,
            "required_tokens": 9, "planned_tasks": 1}
    print(name, write(args.out / f"{name}.json", plan))


if __name__ == "__main__":
    main()
