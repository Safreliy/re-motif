"""Seal the fused-only B confirmation protocol's open admission cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

REVISION = "5d62763"
PROTOCOL = "mosaic22/protocol.json"
LOCK = "mosaic22/b_confirm/protocol.json"
NVRTC = "mosaic22/profile/nvrtc_qmv.py"
KERNEL = "mosaic22/profile/fused_qmv.cu"
WORKER = "mosaic22/b_confirm/worker.py"
PROFILES = (("fixed-256", 256, 420), ("fixed-2048", 2048, 560),
            ("fixed-8192", 8192, 720), ("eos", None, 420))


def load_code():
    paths = (PROTOCOL, LOCK, WORKER,
             *(f"mosaic22/b_confirm/{name}.py" for name in ("plan", "preflight")),
             *(f"mosaic22/model/{name}.py" for name in
               ("runtime", "smoke", "worker", "target", "fused_experts", "fast_route")),
             "mosaic22/draft/verify.py", "mosaic22/c_spec/worker.py", "mosaic22/q_open/plan.py")
    files = {path: git_blob(REVISION, path) for path in paths}
    checked = {WORKER: "58a5565c", LOCK: "2c4c4a42", "mosaic22/b_confirm/plan.py": "67713b00",
               "mosaic22/b_confirm/preflight.py": "fc9b009d"}
    for path, digest in checked.items():
        if not sha(files[path]).startswith(digest):
            raise RuntimeError(f"Different B source than the audited revision: {path}")
    for path in (NVRTC, KERNEL, *(f"mosaic22/ops/{name}" for name in OPS)):
        files[path] = Path(path).read_bytes()
    artifacts = json.loads(files[LOCK])["artifacts"]
    if sha(files["mosaic22/model/fused_experts.py"]) != artifacts["fused_experts_sha256"]:
        raise RuntimeError("The fused expert patch differs from the frozen patch")
    return files


def stage(opt, files, label, context, timeout):
    base = f"B-FUSED-CONF-01-{label}-{opt.stage}"
    output = opt.dest / base
    meta = output / "meta"
    installed = dict(files)
    installed["profile.json"] = as_json({
        "revision": REVISION, "profile": label, "smoke_sha256": sha(opt.smoke.read_bytes()),
        "micro_case_sha256": sha(opt.micro_case.read_bytes()),
        "predecessor_sha256": sha(opt.predecessor.read_bytes()),
        "code_sha256": {path: sha(data) for path, data in sorted(files.items())},
    })
    installed["proof.json"] = opt.proof.read_bytes()
    for name, data in installed.items():
        path = meta / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    plans = (output / "plans").resolve()
    args = [sys.executable, "-B", "-m", "mosaic22.b_confirm.plan", "--out", str(plans),
            "--profile", "profile.json", "--proof", "proof.json", "--protocol", PROTOCOL,
            "--b-protocol", LOCK, "--nvrtc", NVRTC, "--stage", opt.stage,
            "--series-s", str(90 + 3 * timeout)]
    if opt.stage == "pilot":
        prior = (opt.prior_dir / label / "terminal.json").resolve()
        args += ["--prior-terminal", str(prior)]
    if context is None:
        args += ["--mode", "real_eos", "--q-open", str(opt.q_open.resolve())]
    else:
        args += ["--context", str(context), "--source-dir", str(opt.source_dir.resolve())]
    subprocess.run(args, cwd=meta, check=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    plan = json.loads((plans / f"{base}.json").read_bytes())
    installed["cases.json"] = (plans / f"{base}.cases.json").read_bytes()
    plan["protocol"] = f"{base}/{PROTOCOL}"
    plan["proof"] = f"{base}/proof.json"
    prefix = f"{ROOT}/{base}"
    plan["command"][2] = f"{prefix}/{WORKER}"
    values = {"--inputs": f"{ROOT}/S-open-v3/open", "--binding": f"{prefix}/profile.json",
              "--dev": f"{prefix}/{LOCK}", "--cases": f"{prefix}/cases.json",
              "--nvrtc": f"{prefix}/{NVRTC}"}
    for flag, value in values.items():
        plan["command"][plan["command"].index(flag) + 1] = value
    manifest = f"manifest-{opt.stage}.json"
    installed[manifest] = as_json(plan)
    seal = {name: {"bytes": len(data), "sha256": sha(data)} for name, data in sorted(installed.items())}
    (output / "build.json").write_bytes(as_json(seal))
    with zipfile.ZipFile(output / (base + ".zip"), "w") as archive:
        for name, data in sorted(installed.items()):
            item = zipfile.ZipInfo(name, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, data)
    print(base, seal[manifest]["sha256"], sha((output / "build.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "proof", "smoke", "source-dir", "q-open", "micro-case", "predecessor"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage", choices=("short", "pilot"), default="short")
    parser.add_argument("--prior-dir", type=Path)
    parser.add_argument("--profile", choices=tuple(label for label, _, _ in PROFILES))
    opt = parser.parse_args()
    if opt.stage == "pilot" and (opt.prior_dir is None or opt.profile is None):
        raise RuntimeError("An open pilot must bind one selected profile and its completed short receipt")
    micro = json.loads(opt.micro_case.read_bytes())["row"]
    files = load_code()
    lock = json.loads(files[LOCK])
    previous = json.loads(opt.predecessor.read_bytes())
    if (micro["numerical_pass"] is not True or micro["kernel_sha256"] != sha(files[KERNEL])
            or previous["status"] != "complete"
            or sha(opt.predecessor.read_bytes()) != lock["predecessor"]["terminal_sha256"]):
        raise RuntimeError("B admission requires the frozen successful micro and end-to-end predecessor")
    for label, context, timeout in PROFILES:
        if opt.profile is None or opt.profile == label:
            stage(opt, files, label, context, timeout)


if __name__ == "__main__":
    main()
