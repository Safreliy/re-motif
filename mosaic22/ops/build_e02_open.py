"""Seal the separately reviewed E-02 L0 open short or its linked three-case pilot."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from build_draft import OPS, ROOT
from build_smoke import as_json, git_blob, sha
from queue_runner import preparation_sha256

COMMIT = "1d07f36"
OPEN = "mosaic22/external/e02-open.json"
PROTOCOL = "mosaic22/external/e02-protocol.json"


def verified_single(directory, plan_name):
    terminal_raw = (directory / "terminal.json").read_bytes()
    terminal = json.loads(terminal_raw)
    case = (directory / "case-00000.json").read_bytes()
    plan = (directory / plan_name).read_bytes()
    if (terminal["status"] != "complete" or terminal["receipts"] != [sha(case)]
            or terminal["plan_sha256"] != sha(plan)):
        raise RuntimeError("The admission predecessor is absent, unbound, or incomplete")
    return terminal, json.loads(case)["row"], sha(terminal_raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "fixtures", "smoke", "tile", "proof"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--layer", choices=(0, 20, 39), type=int, default=0)
    parser.add_argument("--l0-pilot", type=Path)
    parser.add_argument("--stage", choices=("short", "pilot"), required=True)
    parser.add_argument("--startup-s", type=int, required=True)
    parser.add_argument("--series-s", type=int, required=True)
    parser.add_argument("--prior-terminal", type=Path)
    parser.add_argument("--prior-staging", type=Path)
    opt = parser.parse_args()
    base = f"E-02-L{opt.layer}-open-{opt.stage}"
    tile, estimate, tile_sha = verified_single(opt.tile, "manifest-tile.json")
    if tile["package_id"] != "E-02-L0-tile" or not estimate["linear_full_layer_encode_estimate_s"] > 0:
        raise RuntimeError("Expected measured E-02 L0 tile")
    meta = opt.dest / "meta"
    l0_anchor = None
    if opt.layer != 0:
        if opt.l0_pilot is None:
            raise RuntimeError("Another layer requires the successful open L0 pilot")
        raw = (opt.l0_pilot / "terminal.json").read_bytes()
        l0 = json.loads(raw)
        if l0["package_id"] != "E-02-L0-pilot" or l0["status"] != "complete" or len(l0["receipts"]) != 3:
            raise RuntimeError("L0 did not complete all three open inputs")
        new_keys = []
        peaks = []
        for index, digest in enumerate(l0["receipts"]):
            record = (opt.l0_pilot / f"case-{index:05d}.json").read_bytes()
            if sha(record) != digest:
                raise RuntimeError("L0 case digest disagrees with its terminal receipt")
            row = json.loads(record)["row"]
            new_keys.append(preparation_sha256(row))
            peaks.extend((row["peak_cuda_reserved"], row["preparation"]["peak_cuda_reserved"]))
        if len(set(new_keys)) != 1:
            raise RuntimeError("L0 preparation did not remain fixed")
        l0_anchor = {"terminal_sha256": sha(raw), "minimum_free_vram_bytes": max(peaks)}
    meta.mkdir(parents=True, exist_ok=True)
    definitions = {
        "mosaic22/model": ("runtime.py", "smoke.py", "worker.py", "target.py"),
        "mosaic22/draft": ("dev_inputs.py", "verify.py"),
        "mosaic22/external": ("e02_worker.py", "e02_plan.py", "e02-open.json",
                              "e02-protocol.json", "codec.py", "partial.py", "full_layer.py", "layout.py"),
    }
    files = {f"{folder}/{name}": git_blob(COMMIT, f"{folder}/{name}") for folder, names in definitions.items()
             for name in names}
    for path in OPS:
        files["mosaic22/ops/" + path] = Path("mosaic22/ops", path).read_bytes()
    lock = json.loads(files[OPEN])
    for split in ("train", "pilot"):
        for record in lock["split"][split]:
            name = record["id"] + ".json"
            data = (opt.fixtures / split / name).read_bytes()
            if sha(data) != record["file_sha256"]:
                raise RuntimeError(f"Open E-02 source changed: {name}")
            files[f"source/{split}/{name}"] = data
    profile_path = "profile.json"
    files[profile_path] = as_json(
        {"commit": COMMIT, "smoke_sha256": sha(opt.smoke.read_bytes()), "layer": opt.layer, "l0_pilot": l0_anchor,
         "tile_terminal_sha256": tile_sha, "files": {p: sha(b) for p, b in sorted(files.items())}}
    )
    preparation = None
    if opt.stage == "pilot":
        if opt.prior_terminal is None or opt.prior_staging is None:
            raise RuntimeError("Pilot requires its actual short and sealed staging metadata")
        terminal, case, _ = verified_single(opt.prior_terminal.parent, "manifest-short.json")
        if terminal["package_id"] != f"E-02-L{opt.layer}-short" or terminal["required_tokens"] != 63:
            raise RuntimeError("Wrong E-02 short predecessor")
        preparation = preparation_sha256(case)
        checked_profile = (opt.prior_staging / "profile.json").read_bytes()
        if sha(checked_profile) != terminal["profile_sha256"]:
            raise RuntimeError("Short profile SHA changed")
        before = json.loads(checked_profile)
        if before["commit"] != COMMIT or before["tile_terminal_sha256"] != tile_sha or before["layer"] != opt.layer:
            raise RuntimeError("Short profiles differ in model revision or tile gate")
        short_archive = opt.prior_staging / f"E-02-L{opt.layer}-open-short.zip"
        with zipfile.ZipFile(short_archive) as previous:
            for name in OPS:
                path = f"mosaic22/ops/{name}"
                files[path] = previous.read(path)
        for path, digest in before["files"].items():
            if sha(files[path]) != digest:
                raise RuntimeError(f"Short execution binding changed: {path}")
        files[profile_path] = checked_profile
    files["proof.json"] = opt.proof.read_bytes()
    proof = json.loads(files["proof.json"])
    if proof["decision"] != "GO" or proof["tile_terminal_sha256"] != tile_sha:
        raise RuntimeError("Missing operator tile decision")
    for path in ("proof.json", profile_path, OPEN, PROTOCOL, "mosaic22/external/e02_plan.py"):
        (meta / Path(path).name).write_bytes(files[path])
    tool = [sys.executable, "-B", str(meta / "e02_plan.py"), "--out", str(opt.dest / "cases"),
            "--profile", str(meta / profile_path), "--proof", str(meta / "proof.json"),
            "--protocol", str(meta / Path(PROTOCOL).name), "--open-lock", str(meta / Path(OPEN).name),
            "--layer", str(opt.layer), "--stage", opt.stage, "--startup-s", str(opt.startup_s),
            "--series-s", str(opt.series_s), "--timeout-s", "180", "--planned-tasks", "3"]
    if opt.stage == "pilot":
        if opt.prior_terminal is None:
            raise RuntimeError("Three-case pilot requires its exact short predecessor")
        tool.extend(("--prior-terminal", str(opt.prior_terminal)))
    subprocess.run(tool, check=True)
    maker_id = f"E-02-L{opt.layer}-{opt.stage}"
    plan = json.loads((opt.dest / f"cases/{maker_id}.json").read_bytes())
    files["cases.json"] = (opt.dest / f"cases/{maker_id}.cases.json").read_bytes()
    manifest = f"manifest-{opt.stage}.json"
    plan["protocol"] = f"{base}/{PROTOCOL}"
    plan["proof"] = f"{base}/proof.json"
    prefix = f"{ROOT}/{base}"
    plan["command"][2] = f"{prefix}/mosaic22/external/e02_worker.py"
    paths = {"--binding": f"{prefix}/{profile_path}", "--inputs": f"{ROOT}/S-open-v3/open",
             "--wheel": f"{ROOT}/E-local-v1/wheel/gguf-0.19.0-py3-none-any.whl",
             "--open-lock": f"{prefix}/{OPEN}", "--source-dir": f"{prefix}/source",
             "--cases": f"{prefix}/cases.json"}
    for flag, value in paths.items():
        plan["command"][plan["command"].index(flag) + 1] = value
    if preparation is not None:
        plan["preparation_sha256"] = preparation
    if l0_anchor is not None:
        plan["minimum_free_vram_bytes"] = l0_anchor["minimum_free_vram_bytes"]
    files[manifest] = as_json(plan)
    for name in (manifest, profile_path):
        (opt.dest / name).write_bytes(files[name])
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    (opt.dest / "build.json").write_bytes(as_json(receipt))
    package = opt.dest / (base + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print(manifest, receipt[manifest]["sha256"], "build.json", sha((opt.dest / "build.json").read_bytes()))


if __name__ == "__main__":
    main()
