"""Seal the bounded E-02 L0 tile without admitting full-layer runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha

COMMIT = "ddf7ecd"
BASE = "E-02-L0"
OPEN = "mosaic22/external/e02-open.json"
PROTOCOL = "mosaic22/external/e02-protocol.json"
WHEEL = "gguf-0.19.0-py3-none-any.whl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixtures", "smoke", "proof"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    opt.dest.mkdir(parents=True, exist_ok=True)
    metadata = opt.dest / "meta"
    metadata.mkdir(exist_ok=True)
    inputs = {
        "mosaic22/model": ("runtime.py", "smoke.py", "worker.py", "target.py"),
        "mosaic22/draft": ("dev_inputs.py", "verify.py"),
        "mosaic22/external": ("e02_worker.py", "e02_plan.py", "e02-open.json", "e02-protocol.json",
                              "codec.py", "partial.py", "full_layer.py", "layout.py"),
    }
    files = {f"{folder}/{name}": git_blob(COMMIT, f"{folder}/{name}") for folder, names in inputs.items()
             for name in names}
    pins = {"mosaic22/external/e02_worker.py": "2feaaf9f",
            "mosaic22/external/e02_plan.py": "3420bc10", OPEN: "ee86235a"}
    for path, digest in pins.items():
        if not sha(files[path]).startswith(digest):
            raise RuntimeError(f"Unverified E-02 file {path}")
    for path in OPS:
        files["mosaic22/ops/" + path] = Path("mosaic22/ops", path).read_bytes()
    lock = json.loads(files[OPEN])
    for split in ("train", "pilot"):
        for row in lock["split"][split]:
            name = row["id"] + ".json"
            raw = (opt.fixtures / split / name).read_bytes()
            if sha(raw) != row["file_sha256"]:
                raise RuntimeError(f"Changed E-02 open fixture {split}/{name}")
            files[f"source/{split}/{name}"] = raw
    files["proof.json"] = opt.proof.read_bytes()
    files["profile.json"] = as_json(
        {"commit": COMMIT, "smoke_sha256": sha(opt.smoke.read_bytes()), "scope": "L0, V01, 16 experts",
         "files": {path: sha(raw) for path, raw in sorted(files.items())}}
    )
    paths = ("proof.json", "profile.json", OPEN, PROTOCOL, "mosaic22/external/e02_plan.py")
    for path in paths:
        (metadata / Path(path).name).write_bytes(files[path])
    command = [sys.executable, "-B", str(metadata / "e02_plan.py"), "--out", str(opt.dest / "cases"),
               "--profile", str(metadata / "profile.json"), "--proof", str(metadata / "proof.json"),
               "--protocol", str(metadata / Path(PROTOCOL).name), "--open-lock",
               str(metadata / Path(OPEN).name), "--layer", "0", "--stage", "tile",
               "--startup-s", "120", "--series-s", "600", "--timeout-s", "90", "--planned-tasks", "1"]
    subprocess.run(command, check=True)
    plan = json.loads((opt.dest / "cases/E-02-L0-tile.json").read_bytes())
    files["cases.json"] = (opt.dest / "cases/E-02-L0-tile.cases.json").read_bytes()
    plan["protocol"] = f"{BASE}/{PROTOCOL}"
    plan["proof"] = f"{BASE}/proof.json"
    prefix = f"{ROOT}/{BASE}"
    plan["command"][2] = f"{prefix}/mosaic22/external/e02_worker.py"
    paths = {"--binding": f"{prefix}/profile.json", "--inputs": f"{ROOT}/S-open-v3/open",
             "--wheel": f"{ROOT}/E-local-v1/wheel/{WHEEL}", "--open-lock": f"{prefix}/{OPEN}",
             "--source-dir": f"{prefix}/source", "--cases": f"{prefix}/cases.json"}
    for flag, new_path in paths.items():
        plan["command"][plan["command"].index(flag) + 1] = new_path
    tag = "manifest-tile.json"
    files[tag] = as_json(plan)
    (opt.dest / tag).write_bytes(files[tag])
    (opt.dest / "profile.json").write_bytes(files["profile.json"])
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(receipt))
    package = opt.dest / (BASE + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print(tag, receipt[tag]["sha256"], "build.json", sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()
