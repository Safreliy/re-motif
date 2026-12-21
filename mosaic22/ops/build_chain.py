"""Assemble the already admitted independent A, C, D and E-02 open packages."""
import argparse
import json
import re
from pathlib import Path
import zipfile

from build_draft import OPS
from build_smoke import as_json, sha

DEFAULT = (
    ("A-c256-v1", "b8", "stage-A"),
    ("C-ORACLE-01", "bounded", "stage-C-oracle"),
    ("D-DEV-01-private_copy-256-k2", "short", "stage-D-private_copy"),
    ("D-DEV-01-no_bank-256-k2", "short", "stage-D-no_bank"),
    ("D-DEV-01-suffix-256-k2", "short", "stage-D-suffix"),
    ("D-DEV-01-fast_route-256-k2", "short", "stage-B-route"),
    ("E-02-L0", "tile", "stage-E02"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, default=Path("scratch"))
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--name", default="Open-CHAIN-01")
    parser.add_argument("--entry", action="append", default=[])
    parser.add_argument("--conductor", type=int, nargs="+")
    parser.add_argument("--verified", type=int, nargs="+")
    parser.add_argument("--budget-s", type=int, default=7200)
    parser.add_argument("--q-phase", choices=("generation", "nll"))
    parser.add_argument("--e-main", action="store_true")
    opt = parser.parse_args()
    if not re.fullmatch(r"Open-CHAIN-[0-9]{2}", opt.name):
        raise ValueError("Invalid chain deployment name")
    entries = [item.split(":") for item in opt.entry] if opt.entry else DEFAULT
    if opt.entry and (not opt.conductor or not opt.verified):
        raise ValueError("New chain scope requires its separate approvals")
    if opt.budget_s <= 0:
        raise ValueError("Chain budget must be positive")
    if opt.q_phase and opt.budget_s != {"generation": 8400, "nll": 3600}[opt.q_phase]:
        raise ValueError("Q generation and NLL use separate frozen budgets")
    if opt.e_main and (opt.q_phase or opt.budget_s != 7200 or len(entries) != 3):
        raise ValueError("E main requires three separate layers sharing one 7200 second budget")

    opt.dest.mkdir(parents=True, exist_ok=True)
    files = {f"mosaic22/ops/{name}": Path("mosaic22/ops", name).read_bytes()
             for name in (*OPS, "run_chain.py")}
    result, layers = [], []
    for base, arm, stage in entries:
        staging = opt.scratch / stage
        manifest_name = f"manifest-{arm}.json"
        runner = "mosaic22/ops/queue_runner.py"
        with zipfile.ZipFile(staging / (base + ".zip")) as archive:
            manifest = archive.read(manifest_name)
            runner_sha = sha(archive.read(runner))
        bound = json.loads((staging / "build.json").read_bytes())
        if runner_sha != bound[runner]["sha256"] or sha(manifest) != bound[manifest_name]["sha256"]:
            raise RuntimeError(f"Staging binding mismatch for {base}")
        plan = json.loads(manifest)
        if opt.e_main:
            if plan["stage"] != "main" or "preparation_sha256" not in plan:
                raise ValueError("E main chain accepts only sealed full layer main plans")
            layers.append(plan["e02_layer"])
        if opt.q_phase and not all((case.get("mode") == "nll") == (opt.q_phase == "nll")
                                   for case in plan["tasks"]):
            raise ValueError("A Q package cannot spend the other phase's budget")
        result.append({
            "package_id": plan["package_id"], "manifest": f"{base}/{manifest_name}",
            "manifest_sha256": sha(manifest), "runner": f"{base}/{runner}",
            "runner_sha256": runner_sha, "min_start_s": plan["startup_s"] + plan["timeout_s"],
            "process_timeout_s": plan["series_s"] + 30,
        })
    if opt.e_main and sorted(layers) != [0, 20, 39]:
        raise ValueError("E main must bind each layer exactly once")
    files["manifest-chain.json"] = as_json(
        {"scope": "Open bounded work only, no full D or E and no repeats.",
         **({"scope": "Separate Q confirmation phase", "q_phase": opt.q_phase} if opt.q_phase else {}),
         **({"scope": "Separate E main layers", "e_main": True} if opt.e_main else {}),
         "conductor_notices": opt.conductor or [14018, 14034, 14046, 14064],
         "verified_notices": opt.verified or [14015, 14047, 14058, 14081],
         "runs": result, "budget_s": opt.budget_s}
    )
    receipt = {path: {"bytes": len(raw), "sha256": sha(raw)} for path, raw in sorted(files.items())}
    for path in ("manifest-chain.json",):
        (opt.dest / path).write_bytes(files[path])
    (opt.dest / "build.json").write_bytes(as_json(receipt))
    package = opt.dest / (opt.name + ".zip")
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, raw in sorted(files.items()):
            item = zipfile.ZipInfo(path, date_time=(2026, 12, 21, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, raw)
    print(package, sha(package.read_bytes()))
    print("manifest-chain.json", receipt["manifest-chain.json"]["sha256"])


if __name__ == "__main__":
    main()
