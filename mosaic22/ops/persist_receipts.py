"""Copy only SHA-bound experiment metadata and numeric receipts out of scratch."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def persist(base, arm, staging, mirror, output):
    local = mirror / arm
    terminal_raw = (local / "terminal.json").read_bytes()
    terminal = json.loads(terminal_raw)
    package = terminal["package_id"]
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "plans"
    evidence = output / arm
    metadata.mkdir(exist_ok=True)
    evidence.mkdir(exist_ok=True)
    build_path = staging / "build.json"
    build = json.loads(build_path.read_bytes())
    with zipfile.ZipFile(staging / (base + ".zip")) as archive:
        manifest = archive.read(f"manifest-{arm}.json")
        if sha(manifest) != terminal["plan_sha256"] or json.loads(manifest)["package_id"] != package:
            raise RuntimeError("Terminal case is bound to another manifest")
        for name in (f"manifest-{arm}.json", "profile.json", f"profile-{arm}.json",
                     "proof.json", "audit.json"):
            if name in build:
                data = archive.read(name)
                if sha(data) != build[name]["sha256"]:
                    raise RuntimeError(f"Sealed metadata changed: {name}")
                (metadata / name).write_bytes(data)
        shutil.copy2(build_path, output / "build.json")
    for pos, expected in enumerate(terminal["receipts"]):
        name = f"case-{pos:05d}.json"
        data = (local / name).read_bytes()
        if sha(data) != expected or json.loads(data)["plan_sha256"] != terminal["plan_sha256"]:
            raise RuntimeError(f"Case in receipt chain fails SHA: {name}")
        (evidence / name).write_bytes(data)
    for name in ("owner.json", "worker.json", "terminal.json"):
        if (local / name).exists():
            shutil.copy2(local / name, evidence / name)
    return {"package": package, "terminal_sha256": sha(terminal_raw),
            "status": terminal["status"], "cases": len(terminal["receipts"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--arms", required=True, nargs="+")
    for name in ("staging", "mirror", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    for arm in opt.arms:
        row = persist(opt.base, arm, opt.staging, opt.mirror, opt.output)
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
