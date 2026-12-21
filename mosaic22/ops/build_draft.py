"""Package the independently audited D commit without changing its worker."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from build_smoke import as_json, git_blob, sha

COMMIT = "e605a0f"
ROOT = "E:/MosaicXXII"
PINNED = {
    "draft/make_plan.py": "118352b6e0e469fbb40654d2f6fc812f0b0be418601580f8727a0700c5aaf93f",
    "draft/worker.py": "5829c005026085ccf63165782c41d4442456c7b00234400314f0a96890be79be",
    "draft/dev.json": "94c70a8bc08b2f896ef319e1189ed7d9db9301ae7c25f850758fe76556ed38ad",
}
OPS = ["guard.py", "queue_runner.py", "process_job.py"]


def prepare(dest, stage, arm, smoke, proof, fixtures, checkpoint, profile=None, k=2, context=256):
    protocol_path = "mosaic22/protocol.json"
    files = {protocol_path: git_blob(COMMIT, protocol_path)}
    for directory, names in (
        ("model", ("fast_route", "runtime", "smoke", "target", "worker")),
        ("draft", ("dev_inputs", "graph", "make_plan", "phase_budget", "train", "verify", "worker")),
    ):
        for name in names:
            path = f"mosaic22/{directory}/{name}.py"
            files[path] = git_blob(COMMIT, path)
    files["mosaic22/draft/dev.json"] = git_blob(COMMIT, "mosaic22/draft/dev.json")
    for path, digest in PINNED.items():
        if sha(files["mosaic22/" + path]) != digest:
            raise RuntimeError(f"Unverified D code revision in {path}")
    for path in OPS:
        files["mosaic22/ops/" + path] = Path("mosaic22/ops", path).read_bytes()
    files["proof.json"] = proof.read_bytes()
    audit = json.loads(files["proof.json"])
    if audit["independent_worker_sha256"] != PINNED["draft/worker.py"] or audit["decision"] != "GO":
        raise RuntimeError("Independent D launch proof missing")
    if json.loads(smoke.read_bytes())["status"] != "pass":
        raise RuntimeError("D requires both frozen S arms to pass")
    files["profile.json"] = as_json(
        {"commit": COMMIT, "frozen_smoke_sha256": sha(smoke.read_bytes()),
         "model_and_worker": {path: sha(raw) for path, raw in sorted(files.items())
                              if path.startswith(("mosaic22/model/", "mosaic22/draft/"))}}
    ) if profile is None else profile.read_bytes()
    dest.mkdir(parents=True, exist_ok=True)
    metadata = dest / "meta"
    metadata.mkdir(exist_ok=True)
    plan_tool = metadata / "make_plan.py"
    plan_tool.write_bytes(files["mosaic22/draft/make_plan.py"])
    for basename, archive_path in {
        "protocol.json": protocol_path, "profile.json": "profile.json",
        "proof.json": "proof.json", "dev.json": "mosaic22/draft/dev.json",
    }.items():
        (metadata / basename).write_bytes(files[archive_path])
    (dest / "profile.json").write_bytes(files["profile.json"])
    pilot = fixtures / "pilot.json"
    package = "D-DEV-01-train" if stage == "train" else f"D-DEV-01-{arm}-{context}-k{k}-short"
    base, suffix = package.rsplit("-", 1)
    command = [sys.executable, "-B", str(plan_tool), "--out", str(dest / "sealed"),
               "--protocol", str(metadata / "protocol.json"),
               "--profile", str(metadata / "profile.json"),
               "--proof", str(metadata / "proof.json"), "--dev", str(metadata / "dev.json"),
               "--pilot-lock", str(pilot), "--stage", stage, "--arm", arm, "--k", str(k),
               "--context", str(context), "--startup-s", "120",
               "--series-s", "900" if stage == "train" else "600",
               "--planned-tasks", "1" if stage == "train" else "3",
               "--worker", f"{base}/mosaic22/draft/worker.py",
               "--candidate-inputs", "S-open-v3/open"]
    if checkpoint:
        command += ["--checkpoint-sha256", checkpoint]
    subprocess.run(command, check=True)
    original_path = dest / "sealed" / (package + ".json")
    plan = json.loads(original_path.read_bytes())
    original_cases = dest / "sealed" / (package + ".cases.json")
    files["cases.json"] = original_cases.read_bytes()
    plan["protocol"] = f"{base}/{protocol_path}"
    plan["proof"] = f"{base}/proof.json"
    if stage == "train":
        plan["stage"] = "bounded"
    values = {"--binding": f"{ROOT}/{base}/profile.json",
              "--dev": f"{ROOT}/{base}/mosaic22/draft/dev.json",
              "--cases": f"{ROOT}/{base}/cases.json", "--pilot": f"{ROOT}/{base}/pilot"}
    for flag, new_value in values.items():
        plan["command"][plan["command"].index(flag) + 1] = new_value
    filename = f"manifest-{suffix}.json"
    files[filename] = as_json(plan)
    paths = ["P01"] if stage == "short" else ["P01", "P02", "P03", "P04", "P05", "P06"]
    dev = json.loads(files["mosaic22/draft/dev.json"])
    for name in paths:
        raw = (fixtures / f"{name}.json").read_bytes()
        if sha(raw) != dev["pilot"]["case_file_sha256"][name]:
            raise RuntimeError(f"Changed D pilot tokens: {name}")
        files[f"pilot/{name}.json"] = raw
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in files.items()}
    (dest / "build.json").write_bytes(as_json(receipt))
    package_path = dest / (base + ".zip")
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package_path, sha(package_path.read_bytes()))
    print(filename, receipt[filename]["sha256"], "build.json", sha((dest / "build.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "smoke", "proof", "fixtures"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage", choices=("train", "short"), required=True)
    parser.add_argument("--arm", default="shared")
    parser.add_argument("--checkpoint")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--k", choices=(1, 2, 3, 4, 8), default=2, type=int)
    parser.add_argument("--context", choices=(256, 2048, 8192), default=256, type=int)
    args = parser.parse_args()
    prepare(**vars(args))


if __name__ == "__main__":
    main()
