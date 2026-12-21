"""Build the frozen S package using the open XXI reference rows, never its runner."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

from inventory import ARCHIVE, ARCHIVE_SHA, ssh_ps

PROTOCOL_COMMIT = "ff2977963d38fd492a8706002d6454c26868c93c"
PROTOCOL_SHA = "6a3d99a3217f5e5334b75989a800219a7d523a102e1696143f91b7f6fe771a5d"
CODE_COMMIT = "1d5cfca422965b363e5de82ee7e2896c8e99847c"
CODE = ("runtime.py", "smoke.py", "worker.py")
OPS = ("guard.py", "process_job.py", "queue_runner.py")
ROOT = "E:/MosaicXXII"
OPEN = (
    "open-binding.json", "dp6-signatures.json",
    "r34_dp6dd5.dev.jsonl", "r38_dd5shared2001.dev.jsonl",
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def as_json(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()


def git_blob(commit, path):
    return subprocess.check_output(["git", "show", f"{commit}:{path}"])


def test_matrix(raw):
    rows = [json.loads(line) for line in raw.splitlines()]
    return [{"case_id": f'dev/{r["id"]}', "input_sha256": r["token_sha256"], "open": True}
            for r in rows]


def old_reference_rows(binding, arm):
    """Read only bound case IDs and token digests of the open B1 reference."""
    relation = binding["profiles"][arm]["tasks_dev"]
    filename = relation["file"]
    if filename not in {"r34_dp6dd5.tasks_dev.jsonl", "r38_dd5shared2001.tasks_dev.jsonl"}:
        raise ValueError("Unexpected B1 reference")
    script = (
        "$ErrorActionPreference='Stop';[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
        "$p='E:/MosaicXX/summaries/" + filename + "';"
        "if((Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant() -ne '"
        + relation["sha256"] + "') { throw 'B1 SHA mismatch' };"
        "@(Get-Content -Encoding UTF8 -LiteralPath $p|ForEach-Object {"
        "$row=$_|ConvertFrom-Json;"
        "[pscustomobject]@{case_id=('tasks_dev/'+$row.id);input_sha256=$row.token_sha256;open=$true}"
        "})|ConvertTo-Json -Compress"
    )
    return json.loads(ssh_ps(script, 30))


def open_data():
    if sha(ARCHIVE.read_bytes()) != ARCHIVE_SHA:
        raise RuntimeError("XXI archive changed")
    with zipfile.ZipFile(ARCHIVE) as archive:
        files = {f"open/{name}": archive.read("mosaic21/runner/" + name) for name in OPEN}
        sums = archive.read("mosaic21/runner/RUN01-SHA256SUMS").decode().splitlines()
    expected = dict((line.split()[1], line.split()[0]) for line in sums)
    if any(sha(raw) != expected[Path(path).name] for path, raw in files.items()):
        raise RuntimeError("Open smoke archive payload SHA mismatch")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("deployment")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ops-commit")
    args = parser.parse_args()
    base = args.deployment
    if not base.startswith("S-open-v") or not base.removeprefix("S-open-v").isdigit():
        raise ValueError("Unexpected S deployment")
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=True)
    found = open_data()
    protocol_path = "mosaic22/protocol.json"
    found[protocol_path] = git_blob(PROTOCOL_COMMIT, protocol_path)
    if sha(found[protocol_path]) != PROTOCOL_SHA:
        raise RuntimeError("S protocol changed")
    for name in CODE:
        path = f"mosaic22/model/{name}"
        found[path] = git_blob(CODE_COMMIT, path)
    for name in OPS:
        path = f"mosaic22/ops/{name}"
        found[path] = git_blob(args.ops_commit, path) if args.ops_commit else Path(path).read_bytes()
    source_binding = json.loads(found["open/open-binding.json"])
    inventory = {kind: sha(Path(f"mosaic22/results/GPU-INV-{kind}.json").read_bytes())
                 for kind in ("small", "weights")}
    proof = dict(decision="S", conductor_board_pin=5792, independent_code_notice=13908,
                 worker_commit=CODE_COMMIT, protocol_commit=PROTOCOL_COMMIT, inventory=inventory)
    found["proof.json"] = as_json(proof)
    for arm in ("shared2001", "dp6"):
        rows = test_matrix(found["open/" + source_binding["profiles"][arm]["dev"]["file"]])
        rows += old_reference_rows(source_binding, arm)
        if len(rows) != 30 or len({row["case_id"] for row in rows}) != 30:
            raise RuntimeError("Unexpected smoke census")
        binding_path = f"binding-{arm}.json"
        found[binding_path] = as_json({
            "inventory": inventory, "arm": arm, "protocol_sha256": PROTOCOL_SHA,
            "code_and_open_input_sha256": {
                path: sha(found[path]) for path in sorted(found)
                if path.startswith(("mosaic22/model/", "mosaic22/ops/", "open/"))
            }})
        binding_sha = sha(found[binding_path])
        found[f"manifest-{arm}.json"] = as_json({
            "stage": "smoke", "package_id": base + "-" + arm,
            "protocol": f"{base}/{protocol_path}", "protocol_sha256": PROTOCOL_SHA,
            "proof": f"{base}/proof.json", "proof_sha256": sha(found["proof.json"]),
            "profile_sha256": binding_sha,
            "command": [
                "D:/MosaicXI/env/Scripts/python.exe", "-IB", "-u",
                f"{ROOT}/{base}/mosaic22/model/worker.py", "--root", ROOT,
                "--inputs", f"{ROOT}/{base}/open",
                "--binding", f"{ROOT}/{base}/{binding_path}", "--binding-sha256", binding_sha,
                "--arm", arm,
            ],
            "mode": "generation", "require_match": True, "timeout_s": 35, "startup_s": 300,
            "series_s": 1500, "required_tokens": 8192, "planned_tasks": 30, "tasks": rows,
        })
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in found.items()}
    receipt_path = dest / "S-open-build.json"
    receipt_path.write_bytes(as_json(receipt))
    package_path = dest / f"{base}.zip"
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(found.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package_path, sha(package_path.read_bytes()))
    print(receipt_path, sha(receipt_path.read_bytes()))
    for arm in ("shared2001", "dp6"):
        path = f"manifest-{arm}.json"
        print(path, receipt[path]["sha256"], receipt[f"binding-{arm}.json"]["sha256"])


if __name__ == "__main__":
    main()
