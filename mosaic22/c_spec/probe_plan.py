"""Generate bounded to-be-audited B/C/D-02 queue manifests."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from mosaic22.model.runtime import token_sha

FUSED = {"fused", "fused_fast"}
BENCH = FUSED | {"fast_route"}
OPEN_P = {
    "P01": "aa8d3ac608753d8368c397a6fe3b2d20639f0d072bf9f0bbfb1d53d7b89cb042",
    "P02": "c8dd08357f8f438f33fdd2d0d11002fb754582f6c8ebca44fe088e754886d26a",
}
OPEN_Q_SHA = "389dfc7eba0e3321e07f81bae84c9f2a3bc90927e6513ed833e0d9c164b8e86c"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return sha(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "profile", "proof", "protocol", "dev"):
        parser.add_argument("--" + name, type=Path, required=True)
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prefix", type=Path)
    prompt.add_argument("--open-q-eos", type=Path)
    parser.add_argument("--arm", choices=("forced_native_reject", "native_boundary", "native_shared", "native_greedy",
                                          "tiny", "suffix", "fast_route", "fused", "fused_fast"), required=True)
    parser.add_argument("--k", choices=(1, 2, 3, 4, 8), default=2, type=int)
    parser.add_argument("--checkpoint-name", default="shared.pt")
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--nvrtc", type=Path)
    parser.add_argument("--startup-s", type=int, required=True)
    parser.add_argument("--series-s", type=int, required=True)
    args = parser.parse_args()
    root = "E:/MosaicXXII"
    scope = "B" if args.arm in BENCH else "D02" if "native" in args.arm else "C"
    real_eos = args.open_q_eos is not None
    if real_eos:
        if args.arm not in {"forced_native_reject", "native_shared", "native_greedy", "suffix", "tiny",
                            "fused", "fused_fast", "fast_route"} or sha(args.open_q_eos) != OPEN_Q_SHA:
            raise ValueError("EOS pair requires the independently bound open Q requests")
        known = [json.loads(line) for line in args.open_q_eos.read_bytes().splitlines()]
        case = next(row for row in known if row["case_id"] == "open-python-01")
        prefix, ids, required = "QOpenPython01", case["input_ids"], 64
        if token_sha(ids) != case["input_sha256"]:
            raise ValueError("Open EOS case token hash mismatch")
    else:
        prefix = "P01" if scope == "D02" else "P02"
        if sha(args.prefix) != OPEN_P[prefix]:
            raise ValueError(f"{scope} requires independently bound {prefix}")
        ids = json.loads(args.prefix.read_bytes())["ids"][:256]
        required = 9 if scope == "D02" else 17
    name = f"{scope}-{args.arm}-{prefix}-k{args.k}-bounded"
    tasks = [
        {"case_id": f"{name}/{i + 1}", "input_sha256": token_sha(ids), "open": True,
         "input_ids": ids, "arm": args.arm, "steps": required - 1, "timeout_s": 85,
         "warmup": True, "candidate_first": candidate_first, "k": args.k, "real_eos": real_eos}
        for i, candidate_first in enumerate([False, True] if args.arm in BENCH and not real_eos else [False])
    ]
    if args.startup_s <= 0 or args.series_s < args.startup_s + 180 * len(tasks):
        raise ValueError("The bounded cases and startup do not fit")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = args.out / (name + ".cases.json")
    cases_sha = write(cases, tasks)

    def plan_file(path):
        return f"{root}/plans/{path.name}"

    command = [
        "D:/MosaicXI/env/Scripts/python.exe", "-IB", root + "/code/mosaic22/c_spec/worker.py", "--root", root,
        "--inputs", root + "/inputs/open-smoke", "--binding", plan_file(args.profile),
        "--binding-sha256", sha(args.profile), "--cases", plan_file(cases), "--cases-sha256", cases_sha,
        "--dev", plan_file(args.dev), "--dev-sha256", sha(args.dev),
    ]
    if args.arm == "native_shared":
        if (not args.checkpoint_sha256 or not re.fullmatch(r"[a-f0-9]{64}", args.checkpoint_sha256)
                or not re.fullmatch(r"[A-Za-z0-9_-]+\.pt", args.checkpoint_name)):
            raise ValueError("Original shared checkpoint fingerprint required")
        command += ["--checkpoint", f"{root}/checkpoints/{args.checkpoint_name}",
                    "--checkpoint-sha256", args.checkpoint_sha256]
    if args.arm in FUSED:
        if args.nvrtc is None:
            raise ValueError("Bound audited NVRTC glue required")
        command += ["--nvrtc", f"{root}/code/mosaic22/profile/{args.nvrtc.name}",
                    "--nvrtc-sha256", sha(args.nvrtc), "--cuda-source-sha256",
                    sha(args.nvrtc.with_name("fused_qmv.cu"))]
    plan = {"stage": "bounded", "package_id": name, "profile_sha256": sha(args.profile),
            "protocol": f"plans/{args.protocol.name}", "protocol_sha256": sha(args.protocol),
            "proof": f"plans/{args.proof.name}", "proof_sha256": sha(args.proof), "command": command,
            "tasks": tasks, "mode": "generation" if real_eos else "fixed", "require_match": True, "timeout_s": 180,
            "startup_s": args.startup_s, "series_s": args.series_s,
            "required_tokens": required, "planned_tasks": len(tasks)}
    print(name, write(args.out / f"{name}.json", plan))


if __name__ == "__main__":
    main()
