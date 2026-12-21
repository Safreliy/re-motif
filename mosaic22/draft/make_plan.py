"""Write explicitly bound open D training and pilot manifests for the GPU queue."""
import argparse
import hashlib
import json
from pathlib import Path

PROTOCOL_SHA = "6a3d99a3217f5e5334b75989a800219a7d523a102e1696143f91b7f6fe771a5d"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
        out.write("\n")
    return sha(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--profile", type=Path, required=True)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--pilot-lock", type=Path, required=True)
    p.add_argument("--stage", choices=("train", "short", "pilot"), required=True)
    p.add_argument("--arm", choices=("target", "suffix", "shared", "private_copy", "no_bank", "forced_reject", "oracle", "fast_route"),
                   default="shared")
    p.add_argument("--k", choices=(1, 2, 3, 4, 8), default=2, type=int)
    p.add_argument("--context", choices=(256, 2048, 8192), default=256, type=int)
    p.add_argument("--checkpoint-sha256")
    p.add_argument("--prior-terminal", type=Path)
    p.add_argument("--startup-s", type=int, required=True)
    p.add_argument("--series-s", type=int, required=True)
    p.add_argument("--planned-tasks", type=int, required=True)
    p.add_argument("--root", default="E:/MosaicXXII")
    p.add_argument("--python", default="D:/MosaicXI/env/Scripts/python.exe")
    p.add_argument("--worker", default="code/mosaic22/draft/worker.py")
    p.add_argument("--candidate-inputs", default="inputs/open-smoke")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = json.loads(args.dev.read_bytes())
    dev_sha = sha(args.dev)
    if sha(args.protocol) != PROTOCOL_SHA:
        raise ValueError("Unexpected protocol revision")
    if sha(args.pilot_lock) != dev["pilot"]["independent_prompt_lock_sha256"]:
        raise ValueError("Unexpected independent pilot manifest")
    pulse = json.loads(args.pilot_lock.read_bytes())
    stage = "smoke" if args.stage == "train" else args.stage
    if args.stage == "train":
        package = "D-DEV-01-train"
        tasks = [dict(case_id="D/open-distill", input_sha256=dev_sha, open=True, mode="train",
                      controls=["shared", "no_bank", "private_copy"])]
        timeout = 480
        required = 762
    else:
        if args.arm not in {"target", "suffix", "forced_reject", "oracle", "fast_route"} and not args.checkpoint_sha256:
            raise ValueError("Draft probe requires a committed training checkpoint receipt")
        package = f"D-DEV-01-{args.arm}-{args.context}-k{args.k}-{stage}"
        tasks = []
        steps = 8 if stage == "short" else dev["generation"]["fixed_decode_steps"]
        for row in pulse[:1 if stage == "short" else 3]:
            tasks.append(dict(case_id=f"{row['id']}/{args.context}/{args.arm}/k{args.k}",
                              input_sha256=row["token_sha256"][str(args.context)], open=True,
                              mode="paired_probe", pilot_id=row["id"], context=args.context,
                              arm=args.arm, k=args.k, steps=steps, timeout_s=85,
                              warmup=True, pilot_cap=stage == "short",
                              checkpoint_sha256=args.checkpoint_sha256))
        timeout = dev["generation"]["time_limit_seconds"]
        required = dev["generation"]["fixed_decode_steps"] + 1
    cases_name = f"plans/{package}.cases.json"
    files = f"{args.root}/plans/"
    cases_sha = write(args.out / f"{package}.cases.json", tasks)
    command = [args.python, "-IB", f"{args.root}/{args.worker}", "--root", args.root,
               "--inputs", f"{args.root}/{args.candidate_inputs}",
               "--binding", files + args.profile.name, "--binding-sha256", sha(args.profile),
               "--dev", files + args.dev.name, "--dev-sha256", dev_sha,
               "--cases", f"{args.root}/{cases_name}", "--cases-sha256", cases_sha,
               "--pilot", f"{args.root}/inputs/pilot", "--checkpoints", f"{args.root}/checkpoints"]
    plan = dict(package_id=package, protocol=f"plans/{args.protocol.name}", protocol_sha256=PROTOCOL_SHA,
                proof=f"plans/{args.proof.name}", proof_sha256=sha(args.proof),
                profile_sha256=sha(args.profile), stage=stage, mode="fixed", require_match=True,
                startup_s=args.startup_s, timeout_s=timeout, series_s=args.series_s,
                required_tokens=required, planned_tasks=args.planned_tasks, command=command, tasks=tasks)
    if stage in {"short", "pilot"} and args.arm != "target":
        plan["phase_bind"] = "paired_decode_v1"
    if stage == "pilot":
        if args.prior_terminal is None:
            raise ValueError("Full pilot requires a completed short terminal receipt")
        expected = f"D-DEV-01-{args.arm}-{args.context}-k{args.k}-short"
        prior = json.loads(args.prior_terminal.read_bytes())
        if prior["package_id"] != expected or prior["status"] != "complete" or prior["stage"] != "short":
            raise ValueError("Wrong bounded predecessor")
        if prior["profile_sha256"] != plan["profile_sha256"]:
            raise ValueError("Short and full pilot profile differ")
        plan["prior"] = {"terminal": f"queue/{expected}/terminal.json", "sha256": sha(args.prior_terminal)}
    print(package, write(args.out / f"{package}.json", plan))


if __name__ == "__main__":
    main()
