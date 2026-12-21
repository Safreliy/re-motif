"""Make one versioned open A set with bounded profiling and separate batch caps."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zipfile

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops"))
from build_smoke import CODE_COMMIT, PROTOCOL_COMMIT, as_json, git_blob, sha

ROOT = "E:/MosaicXXII"
OPS = ("guard.py", "queue_runner.py", "process_job.py")
LENGTHS = (256, 2048, 8192)


def token_sha(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def build(dest, smoke, proof, fixtures, batch, context, version):
    base = f"A-c{context}-v{version}"
    proto = "mosaic22/protocol.json"
    files = {proto: git_blob(PROTOCOL_COMMIT, proto)}
    for name in ("runtime.py", "smoke.py", "worker.py"):
        path = f"mosaic22/model/{name}"
        files[path] = git_blob(CODE_COMMIT, path)
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        files[path] = Path(path).read_bytes()
    worker = "mosaic22/profile/worker.py"
    files[worker] = Path(worker).read_bytes()
    files["proof.json"] = proof.read_bytes()
    available = {}
    files["fixtures.json"] = b""
    for index in range(1, 9):
        name = f"P{index:02}"
        origin = fixtures if index <= 6 else batch
        record = json.loads((origin / (name + ".json")).read_bytes())
        if record["id"] != name or len(record["ids"]) != 8192:
            raise RuntimeError("Independent source census changed")
        if any(token_sha(record["ids"][:n]) != record["token_sha256"][str(n)] for n in LENGTHS):
            raise RuntimeError("Independent prefix binding changed")
        available[name] = record
    if len({record["source_sha256"] for record in available.values()}) != len(available):
        raise RuntimeError("Sources are not independent")
    files["fixtures.json"] = as_json(available)
    path_prefix = f"{ROOT}/{base}"
    for suffix in ("profile", "b1", "b2", "b4", "b8"):
        profile = suffix == "profile"
        size = 1 if profile else int(suffix[1:])
        take = list(available)[:size]
        cap = 4 if profile else 8
        target = 4 if profile else {1: 64, 2: 32, 4: 24, 8: 16}[size]
        bound = 90 if profile else {1: 120, 2: 150, 4: 170, 8: 180}[size]
        label = "fixed-decode-profile" if profile else "fixed-decode-batch"
        binding = f"profile-{suffix}.json"
        files[binding] = as_json({
            "profile": label, "context": context, "batch": size, "planned_steps": target,
            "model_binding": sha(smoke.read_bytes()), "fixtures_sha256": sha(files["fixtures.json"]),
            "code": {path: sha(raw) for path, raw in files.items() if path.endswith(".py")},
        })
        digest = sha(files[binding])
        plan = dict(
            package_id=base + "-" + suffix, stage="bounded" if profile else "short", mode="fixed",
            protocol=f"{base}/{proto}", protocol_sha256=sha(files[proto]),
            proof=f"{base}/proof.json", proof_sha256=sha(files["proof.json"]),
            profile_sha256=digest, require_match=True, startup_s=120, timeout_s=bound,
            series_s=600, required_tokens=target + 1, planned_tasks=1 if profile else 3,
            tasks=[dict(
                case_id=f"A/{context}/{suffix}", context=context, steps=cap,
                prefixes=[{"name": name, "token_sha256": available[name]["token_sha256"][str(context)]}
                          for name in take],
                input_sha256=token_sha([token for name in take for token in available[name]["ids"][:context]]),
                open=True, warmup=True, profile=profile, pilot_cap=not profile,
                order=["sequential", "batched"] if profile else ["sequential", "batched", "batched", "sequential"],
            )],
            command=["D:/MosaicXI/env/Scripts/python.exe", "-IB", "-u", f"{path_prefix}/{worker}",
                     "--root", ROOT, "--inputs", f"{ROOT}/S-open-v3/open",
                     "--binding", f"{path_prefix}/{binding}", "--binding-sha256", digest,
                     "--fixtures", f"{path_prefix}/fixtures.json", "--fixtures-sha256", sha(files["fixtures.json"])],
        )
        if not profile:
            plan["phase_bind"] = "batch_decode_v1"
        files[f"manifest-{suffix}.json"] = as_json(plan)
    dest.mkdir(parents=True, exist_ok=True)
    metadata_dir = dest / "metadata"
    metadata_dir.mkdir(exist_ok=True)
    for path, raw in files.items():
        if path.startswith(("manifest-", "profile-")):
            (metadata_dir / path).write_bytes(raw)
    (dest / "build.json").write_bytes(as_json(
        {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in files.items()}
    ))
    archive_path = dest / (base + ".zip")
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(archive_path, sha(archive_path.read_bytes()))
    print("build.json", sha((dest / "build.json").read_bytes()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "smoke", "proof", "fixtures", "batch"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--context", choices=LENGTHS, default=256, type=int)
    parser.add_argument("--version", default=1, type=int)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
