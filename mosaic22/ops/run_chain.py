"""Run a sealed list of XXII packages, one validated GPU dispatcher at a time."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from queue_runner import QUEUE_CUTOFF, atomic, hashed_bytes, local_path, utc


def reconcile(package, item, case_ids, result):
    terminal_path = package / "terminal.json"
    if terminal_path.exists():
        raw, digest = hashed_bytes(terminal_path)
        terminal = json.loads(raw)
        if (terminal["plan_sha256"], terminal["package_id"]) != (item["manifest_sha256"], item["package_id"]):
            raise RuntimeError("Chain terminal receipt mismatch")
        result.update(status=terminal["status"], reason=terminal.get("reason"), terminal_sha256=digest)
    elif "status" not in result:
        result.update(status="stopped", reason="Child exited without terminal receipt")
    if result["status"] != "complete":
        reported = {}
        for path in sorted(package.glob("case-*.json")):
            raw, digest = hashed_bytes(path)
            record = json.loads(raw)
            if record["plan_sha256"] != item["manifest_sha256"]:
                raise RuntimeError("Unbound partial chain receipt")
            case_id = record["row"]["case_id"]
            if case_id not in case_ids or case_id in reported:
                raise RuntimeError("Unexpected or duplicate partial case receipt")
            reported[case_id] = digest
        if reported and not terminal_path.exists() and result["status"] == "skipped":
            result["status"] = "incomplete"
        result.update(partial_case_sha256=reported,
                      missing_case_ids=[key for key in case_ids if key not in reported])
    return result


def run(root, chain_path, expected):
    specification = json.loads(hashed_bytes(chain_path, expected)[0])
    directory = chain_path.parent
    state_path = directory / "chain-state.json"
    runs = specification["runs"]
    q_phase = specification.get("q_phase")
    e_main = specification.get("e_main", False)
    if q_phase is not None and specification["budget_s"] != {"generation": 8400, "nll": 3600}.get(q_phase):
        raise RuntimeError("Wrong Q phase budget")
    if len({x["package_id"] for x in runs}) != len(runs):
        raise RuntimeError("Chain duplicates a package")
    if e_main and (q_phase or specification["budget_s"] != 7200 or len(runs) != 3):
        raise RuntimeError("Wrong E main chain budget or layer count")
    tasks, layers = {}, []
    for item in runs:
        manifest = local_path(root, item["manifest"])
        decoded = json.loads(hashed_bytes(manifest, item["manifest_sha256"])[0])
        if decoded["package_id"] != item["package_id"]:
            raise RuntimeError("Chain manifest package mismatch")
        if q_phase and not all((case.get("mode") == "nll") == (q_phase == "nll") for case in decoded["tasks"]):
            raise RuntimeError("A Q package cannot spend the other phase's budget")
        if e_main:
            if decoded["stage"] != "main" or "preparation_sha256" not in decoded:
                raise RuntimeError("Wrong E main package type")
            layers.append(decoded["e02_layer"])
        tasks[item["package_id"]] = [case["case_id"] for case in decoded["tasks"]]
        hashed_bytes(local_path(root, item["runner"]), item["runner_sha256"])
    if e_main and sorted(layers) != [0, 20, 39]:
        raise RuntimeError("E main must bind each layer exactly once")

    if state_path.exists():
        state = json.loads(state_path.read_bytes())
        if state["chain_sha256"] != expected:
            raise RuntimeError("Chain changed on restart")
    else:
        state = {"chain_sha256": expected, "started_utc": utc(),
                 "deadline": min(QUEUE_CUTOFF, time.time() + specification["budget_s"]),
                 "results": [], "status": "active", "current": None}
    if state["status"] in {"finished", "stopped"}:
        return
    state["pid"] = os.getpid()
    atomic(state_path, state)

    for index, item in enumerate(runs):
        if index < len(state["results"]):
            if state["results"][index]["package_id"] != item["package_id"]:
                raise RuntimeError("Chain checkpoint no longer matches package order")
            continue
        remainder = min(QUEUE_CUTOFF, state["deadline"]) - time.time()
        previous_refusal = e_main and state["results"] and state["results"][-1]["status"] != "complete"
        if remainder <= 0 or previous_refusal or (root / "NO_NEW_TASKS").exists():
            if previous_refusal:
                reason = "E main stopped after its previous layer refused admission or failed"
            else:
                reason = "Own chain time budget exhausted" if remainder <= 0 else "Operator stopped dispatch"
            state.update(status="stopped", stop_reason=reason, current=None, omissions=[])
            for later in runs[index:]:
                key = later["package_id"]
                package = local_path(root, str(Path("queue") / key))
                missed = reconcile(package, later, tasks[key], {"package_id": key, "status": "skipped",
                                                               "reason": reason})
                if missed["status"] == "complete":
                    state.setdefault("recovered_terminal", []).append(missed)
                else:
                    state["omissions"].append(missed)
            break
        package = local_path(root, str(Path("queue") / item["package_id"]))
        terminal_path = package / "terminal.json"
        result = {"package_id": item["package_id"], "started_utc": utc()}
        state["current"] = item["package_id"]
        atomic(state_path, state)
        if not terminal_path.exists():
            if remainder < item["min_start_s"]:
                result.update(status="skipped", reason="Insufficient remaining chain budget")
            else:
                cmd = [sys.executable, "-B", "-u", str(local_path(root, item["runner"])),
                       "--root", str(root), "--manifest", item["manifest"],
                       "--sha256", item["manifest_sha256"]]
                if q_phase or e_main:
                    cmd += ["--chain-deadline", str(state["deadline"])]
                with (directory / f"{index:02}.stdout").open("ab") as stdout, (
                    directory / f"{index:02}.stderr"
                ).open("ab") as stderr:
                    try:
                        child = subprocess.run(cmd, check=False, cwd=root, stdout=stdout, stderr=stderr,
                                               timeout=min(remainder, item["process_timeout_s"]))
                        result["exit_code"] = child.returncode
                    except subprocess.TimeoutExpired:
                        result.update(status="stopped", reason="Own chain process watchdog")
        reconcile(package, item, tasks[item["package_id"]], result)
        result["finished_utc"] = utc()
        state["results"].append(result)
        state["current"] = None
        atomic(state_path, state)
    else:
        state["status"] = "finished"
    state["finished_utc"] = utc()
    atomic(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--chain", required=True)
    parser.add_argument("--sha256", required=True)
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    if os.name == "nt" and root != Path("E:/MosaicXXII"):
        raise RuntimeError("GPU chain requires the authorized XXII root")
    chain_path = local_path(root, opt.chain)
    run(root, chain_path, opt.sha256)


if __name__ == "__main__":
    main()
