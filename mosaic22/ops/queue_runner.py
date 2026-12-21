"""Mosaic XXII guarded queue. One manifest per profile and one GPU lock."""
import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import stat
import subprocess
import sys
import threading
import time

from guard import COMPLETE, PHASES, admit, check_b_arms, check_live, early_reject
from process_job import Job, lock

QUEUE_CUTOFF = dt.datetime.fromisoformat("2026-12-22T09:44:19+00:00").timestamp()
FLOOR_BYTES = 12 * 2**30
MAX_LINE = 1024 * 1024
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\Z")
CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,150}\Z")
SHA = re.compile(r"[0-9a-f]{64}\Z")
BAD_FILE = stat.FILE_ATTRIBUTE_REPARSE_POINT


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")


def hashed_bytes(path, expected=None):
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None and actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {path.name}")
    return raw, actual


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as file:
        file.write(encode(value) + b"\n")
        file.flush()
        os.fsync(file.fileno())
    tmp.replace(path)


def load(path):
    return json.loads(hashed_bytes(path)[0])


def local_path(root, relative):
    path = root / relative
    if not path.resolve().is_relative_to(root):
        raise RuntimeError("Path leaves the XXII root")
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.exists() and getattr(parent.lstat(), "st_file_attributes", 0) & BAD_FILE:
            raise RuntimeError("Reparse point inside XXII")
    return path


def case_name(index):
    return f"case-{index:05d}.json"


def validate(plan):
    stage = plan["stage"]
    if stage not in {"short", "pilot", "main", "smoke", "bounded"}:
        raise ValueError("Invalid stage")
    if not ID.fullmatch(plan["package_id"]):
        raise ValueError("Invalid package ID")
    for key in ("profile_sha256", "protocol_sha256", "proof_sha256"):
        if not SHA.fullmatch(plan[key]):
            raise ValueError(f"Invalid digest: {key}")
    if not plan["command"] or not all(type(arg) is str and arg for arg in plan["command"]):
        raise ValueError("Worker command must be a nonempty array of strings")
    tasks = plan["tasks"]
    if (not tasks or stage in {"short"} and len(tasks) != 1
            or stage == "pilot" and not 3 <= len(tasks) <= 6):
        raise ValueError("Invalid task count for stage")
    if len({case["case_id"] for case in tasks}) != len(tasks):
        raise ValueError("Duplicate case ID")
    for task in tasks:
        if not CASE_ID.fullmatch(task["case_id"]) or not SHA.fullmatch(task["input_sha256"]):
            raise ValueError("Invalid case binding")
    reference_nll = plan.get("reference_nll", False)
    if type(reference_nll) is not bool:
        raise ValueError("Invalid reference NLL flag")
    if reference_nll:
        if (stage != "main" or plan["mode"] != "generation" or plan["require_match"] is not False
                or not isinstance(plan.get("prior", {}).get("manifest"), str)
                or plan["startup_s"] != 120 or plan["timeout_s"] != 180):
            raise ValueError("Reference NLL requires a separate main profile and bounded predecessor")
        for task in tasks:
            count, digest = task.get("scored_tokens"), task.get("target_token_sha256")
            if (task.get("mode") != "nll" or type(count) is not int or count < 1
                    or not isinstance(digest, str) or not SHA.fullmatch(digest)):
                raise ValueError("Invalid reference NLL target binding")
        if plan["required_tokens"] != max(task["scored_tokens"] for task in tasks):
            raise ValueError("Reference NLL cap does not cover the sealed task lengths")
    if "preparation_sha256" in plan and (stage not in {"pilot", "main"}
                                         or not SHA.fullmatch(plan["preparation_sha256"])):
        raise ValueError("Invalid E-02 prior preparation digest")
    if stage == "main" and "preparation_sha256" in plan:
        layer = plan.get("e02_layer")
        if (type(layer) is not int or layer not in {0, 20, 39}
                or plan.get("prior", {}).get("terminal") != f"queue/E-02-L{layer}-pilot/terminal.json"
                or plan["startup_s"] != 300 or plan["timeout_s"] != 180 or plan["required_tokens"] != 63
                or plan["mode"] != "fixed" or plan["require_match"] is not True
                or "minimum_free_vram_bytes" not in plan or "minimum_free_host_bytes" not in plan):
            raise ValueError("E-02 main must preserve its own full-layer pilot profile and caps")
    if "minimum_free_vram_bytes" in plan and (type(plan["minimum_free_vram_bytes"]) is not int
            or plan["minimum_free_vram_bytes"] <= 0):
        raise ValueError("Invalid measured VRAM requirement")
    if "minimum_free_host_bytes" in plan and (type(plan["minimum_free_host_bytes"]) is not int
            or plan["minimum_free_host_bytes"] <= 0):
        raise ValueError("Invalid host RAM requirement")
    if "arm_timeout_s" in plan:
        cap = plan["arm_timeout_s"]
        if (plan.get("phase_bind") != "batch_decode_v1" or type(cap) is not int or cap <= 0
                or cap >= plan["timeout_s"] or any(task.get("arm_timeout_s") != cap for task in tasks)):
            raise ValueError("Invalid B per-arm profile cap")
    if plan.get("phase_bind") not in PHASES | {None}:
        raise ValueError("Unknown profile phase binding")
    if plan["mode"] not in {"fixed", "generation"} or type(plan["require_match"]) is not bool:
        raise ValueError("Invalid mode or matching policy")
    for key in ("timeout_s", "startup_s", "series_s", "required_tokens", "planned_tasks"):
        val = plan[key]
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f"Invalid budget: {key}")
    for key in ("required_tokens", "planned_tasks"):
        if type(plan[key]) is not int:
            raise ValueError(f"Expected integer: {key}")
    if plan["stage"] == "main" and plan["planned_tasks"] != len(tasks):
        raise ValueError("Main plan must enumerate exactly the sealed task count")
    if stage in {"short", "pilot", "smoke", "bounded"} and not all(x.get("open") is True for x in tasks):
        raise ValueError("A pre-admission case must be openly identified")


def preparation_sha256(row):
    """Bind external preparation identities independently of case timings."""
    prep = row["preparation"]
    if prep["encoded_experts"] != 256 or prep["validated_matrices"] != 768:
        raise RuntimeError("E-02 did not cover the whole layer")
    train, validation = prep["train_token_sha256"], prep["validation_token_sha256"]
    if len(train) != 12 or len(validation) != 3 or not all(SHA.fullmatch(x) for x in train + validation):
        raise RuntimeError("E-02 train and validation hashes are incomplete")
    corrections = {arm: prep[arm]["repair_tensors"] for arm in ("shared", "private")}
    for arm, tensors in corrections.items():
        if set(tensors) != {"coef", "down", "gate", "links", "mask", "up"} or not all(
            SHA.fullmatch(item["sha256"]) for item in tensors.values()
        ):
            raise RuntimeError(f"E-02 repair fingerprint incomplete for {arm}")
    layout = prep["serialization"]
    if (layout["q4_0_repair"]["layer_bytes"] != layout["mixed_equal"]["layer_bytes"]
            or any(slot["descriptor_count"] != 768 for slot in layout.values())):
        raise RuntimeError("E-02 serialized byte comparison or descriptor census changed")
    binding = {"train": train, "validation": validation, "repairs": corrections,
               "codec": prep["codec_data_sha256"], "serialization": prep["serialization"]}
    return hashlib.sha256(encode(binding)).hexdigest()


def ensure_result(row, case, plan):
    if (row.get("case_id"), row.get("input_sha256")) != (case["case_id"], case["input_sha256"]):
        raise RuntimeError("Worker lost the case binding")
    stop = row.get("stop")
    check_live([row], require_match=plan["require_match"])
    if stop == "timeout":
        if "e02_layer" in plan:
            raise RuntimeError("Timeout in E-02 main package")
        if plan["stage"] in {"smoke", "bounded"}:
            raise RuntimeError("Timeout in a bounded or smoke package")
        return
    if plan.get("reference_nll"):
        verify_nll_score(row, case)
    if "arm_timeout_s" in plan:
        if [arm.get("arm") for arm in row.get("observed_arms", [])] != case["order"]:
            raise RuntimeError("Unbound B ABBA order")
        check_b_arms(guard_row(row), required_tokens=plan["required_tokens"],
                     arm_timeout_s=plan["arm_timeout_s"], margin=1.25 if plan["stage"] == "pilot" else 1)
    expected_preparation = plan.get("preparation_sha256")
    if expected_preparation and preparation_sha256(row) != expected_preparation:
        raise RuntimeError("E-02 preparation changed from the short run")
    if "e02_layer" in plan and (row["layer"] != plan["e02_layer"] or expected_preparation is None):
        raise RuntimeError("E-02 real execution used a different target layer")
    digest_key = "token_sha256" if plan["stage"] == "smoke" else "output_token_sha256"
    if plan["require_match"] and not SHA.fullmatch(row.get(digest_key, "")):
        raise RuntimeError("Missing output-token digest")
    if plan["stage"] == "smoke":
        if stop != "fixed" or row["token_sha256"] != case["input_sha256"]:
            raise RuntimeError("Wrong open smoke result binding")
        return
    if plan["stage"] == "short":
        if row["tokens"] > plan["required_tokens"]:
            raise RuntimeError("Early example exceeded the declared workload")
        return
    if stop not in COMPLETE or row["tokens"] > plan["required_tokens"]:
        raise RuntimeError("Incomplete example")
    if plan["mode"] == "fixed" and (stop != "fixed" or row["tokens"] != plan["required_tokens"]):
        raise RuntimeError("Fixed example did not complete its exact length")
    if stop == "token_limit" and row["tokens"] != plan["required_tokens"]:
        raise RuntimeError("Reported token limit differs from the frozen limit")


def replay(package, plan, plan_sha):
    rows = []
    for index, path in enumerate(sorted(package.glob("case-*.json"))):
        if index >= len(plan["tasks"]) or path.name != case_name(index):
            raise RuntimeError("Receipt sequence contains a gap or duplicate")
        receipt = load(path)
        if receipt["plan_sha256"] != plan_sha:
            raise RuntimeError("Plan binding changed on resume")
        row = receipt["row"]
        ensure_result(row, plan["tasks"][index], plan)
        rows.append(row)
        # Recheck every prefix. A broker cannot resume through a historical breaker.
        check_live(rows, require_match=plan["require_match"])
    return rows


def series_budget(plan, remaining, fixed, tasks=None):
    return {
        **({"arm_timeout_s": plan["arm_timeout_s"]} if "arm_timeout_s" in plan else {}),
        "required_tokens": plan["required_tokens"],
        "timeout_s": plan["timeout_s"],
        "remaining_s": remaining,
        "tasks": plan["planned_tasks"] if tasks is None else tasks,
        "fixed_s": fixed,
    }


def prior_rows(root, plan, stage):
    ref = plan["prior"]
    terminal_path = local_path(root, ref["terminal"])
    terminal = json.loads(hashed_bytes(terminal_path, ref["sha256"])[0])
    if terminal["status"] != "complete" or terminal["stage"] != stage:
        raise RuntimeError("Admission predecessor did not complete")
    match = ("protocol_sha256", "timeout_s", "mode", "require_match")
    if not plan.get("reference_nll"):
        match += ("required_tokens",)
    if terminal["profile_sha256"] != plan["profile_sha256"] or any(terminal[key] != plan[key] for key in match):
        raise RuntimeError("Admission profile does not match the predecessor")
    if terminal.get("arm_timeout_s") != plan.get("arm_timeout_s"):
        raise RuntimeError("B arm cap changed across admission")
    if terminal.get("phase_bind") != plan.get("phase_bind"):
        raise RuntimeError("Phase binding changed across admission")
    if "e02_layer" in plan and terminal["package_id"] != f'E-02-L{plan["e02_layer"]}-pilot':
        raise RuntimeError("E-02 main tried to borrow a different layer pilot")
    open_nll_tasks = None
    if plan.get("reference_nll"):
        prior_manifest = local_path(root, ref["manifest"])
        prior = json.loads(hashed_bytes(prior_manifest, terminal["plan_sha256"])[0])
        if (prior["package_id"] != terminal["package_id"] or prior["stage"] != "bounded"
                or prior["startup_s"] != plan["startup_s"] or terminal["missing"] or terminal["timeouts"]
                or not 3 <= len(prior["tasks"]) == len(terminal["receipts"]) <= 6
                or not all(task.get("open") is True and task.get("mode") == "nll" for task in prior["tasks"])):
            raise RuntimeError("Reference NLL requires all matched open answer scores")
        open_nll_tasks = prior["tasks"]
    rows = []
    for index, sha in enumerate(terminal["receipts"]):
        case = json.loads(hashed_bytes(terminal_path.parent / case_name(index), sha)[0])
        if case["plan_sha256"] != terminal["plan_sha256"]:
            raise RuntimeError("Admission predecessor case failed its binding")
        row = case["row"]
        if open_nll_tasks is not None:
            verify_nll_score(row, open_nll_tasks[index])
        if stage == "pilot" and (row["stop"] not in COMPLETE
                or plan["mode"] == "fixed" and (row["stop"] != "fixed"
                    or row["tokens"] != plan["required_tokens"])):
            raise RuntimeError("Main admission needs complete full-length open requests")
        if "e02_layer" in plan and (row["layer"] != plan["e02_layer"]
                                    or preparation_sha256(row) != plan["preparation_sha256"]):
            raise RuntimeError("E-02 layer or preparation differs from a prior full example")
        rows.append(row)
        check_live(rows, require_match=plan["require_match"])
    return rows


def verify_nll_score(row, case):
    nll = row.get("nll_sum")
    if ((row.get("case_id"), row.get("input_sha256")) != (case["case_id"], case["input_sha256"])
            or row.get("stop") != "fixed" or row.get("tokens") != case["scored_tokens"]
            or row.get("output_token_sha256") != case["target_token_sha256"]
            or row.get("measurement") != "fixed_reference_answer_nll"
            or ("target_ids" in case and row.get("combined_sha256") != case["combined_sha256"])
            or type(nll) not in (int, float) or not math.isfinite(nll) or nll < 0):
        raise RuntimeError("Reference NLL score lost its exact prompt or target binding")


def guard_row(row):
    # Keep model-side elapsed telemetry but budget using actual queue wall time.
    return {**row, "elapsed_s": max(row["elapsed_s"], row["wall_s"])}


def check_free_vram(package, pending_limit):
    report = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if report.returncode or not report.stdout.strip().isdigit():
        raise RuntimeError("Could not verify available VRAM before layer startup")
    available = int(report.stdout.strip()) * 2**20
    atomic(package / "vram-preflight.json", {"free_bytes": available, "required_bytes": pending_limit,
                                             "utc": utc()})
    if available < pending_limit:
        raise RuntimeError("Available VRAM is below the measured peak reserve")


def check_free_host_memory(package, minimum):
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (key, ctypes.c_uint64) for key in ("physical", "available", "page", "available_page",
                                             "virtual", "available_virtual", "extended_virtual")
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if os.name != "nt" or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("Could not verify available physical host RAM before layer startup")
    atomic(package / "ram-preflight.json", {"free_bytes": status.available, "required_bytes": minimum,
                                            "utc": utc()})
    if status.available < minimum:
        raise RuntimeError("Available physical host RAM is below the sealed reserve")


def environment(root, local):
    tmp = local_path(root, "tmp")
    tmp.mkdir(exist_ok=True)
    env = os.environ.copy()
    for key in ("HF_HOME", "TORCH_HOME", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH",
                "XDG_CACHE_HOME", "PYTHONPYCACHEPREFIX"):
        target = local_path(root, str(Path("cache") / key.lower()))
        target.mkdir(parents=True, exist_ok=True)
        env[key] = str(target)
    env.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1", MOSAIC22_ROOT=str(root), MOSAIC22_RUN=str(local))
    return env


class Worker:
    def __init__(self, command, package, env, begin_timeout, binding, expected_cases):
        self.job = Job()
        self.replies = queue.Queue(maxsize=2)
        try:
            self.proc = self.job.start(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--_worker"],
                cwd=package, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
            thread = threading.Thread(target=self._read, daemon=True)
            thread.start()
            ready = self.request(command, begin_timeout)
            if ready.get("event") != "ready" or ready.get("binding_sha256") != binding:
                raise RuntimeError("Startup did not confirm the runtime binding")
            if expected_cases is not None and ready.get("cases") != expected_cases:
                raise RuntimeError("Worker census differs from the frozen package")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while raw := self.proc.stdout.readline(MAX_LINE + 1):
                if len(raw) > MAX_LINE or not raw.endswith(b"\n"):
                    raise RuntimeError("Worker exceeded the NDJSON record limit")
                self.replies.put(json.loads(raw))
            self.replies.put(RuntimeError("Worker closed stdout"))
        except (ValueError, RuntimeError) as error:
            self.replies.put(error)

    def request(self, case, limit):
        if limit <= 0:
            raise TimeoutError("Expired before worker call")
        self.proc.stdin.write(encode(case) + b"\n")
        self.proc.stdin.flush()
        try:
            row = self.replies.get(timeout=limit)
        except queue.Empty as err:
            raise TimeoutError("Worker response watchdog") from err
        if isinstance(row, Exception):
            raise row
        return row

    def close(self):
        self.job.close()


def run(root, package, plan, plan_sha, chain_deadline=None):
    terminal_path = package / "terminal.json"
    if terminal_path.exists():
        terminal = load(terminal_path)
        if terminal["plan_sha256"] != plan_sha:
            raise RuntimeError("Terminal receipt belongs to a different plan")
        return terminal["status"]
    fields = ("stage", "profile_sha256", "protocol_sha256", "timeout_s", "mode",
              "required_tokens", "require_match")
    terminal = {key: plan[key] for key in fields}
    terminal.update(plan_sha256=plan_sha, package_id=plan["package_id"], status="stopped",
                    phase_bind=plan.get("phase_bind"))
    if "arm_timeout_s" in plan:
        terminal["arm_timeout_s"] = plan["arm_timeout_s"]
    pending = package / "pending.json"
    owner = package / "owner.json"
    worker = None
    blocked_reason = None
    try:
        if pending.exists():
            raise RuntimeError("Unresolved worker dispatch on restart; require a new pilot")
        attempt = load(owner) if owner.exists() else {"deadline": time.time() + plan["series_s"]}
        absolute_end = min(QUEUE_CUTOFF, attempt["deadline"])
        if chain_deadline is not None:
            if not math.isfinite(chain_deadline) or chain_deadline <= 0:
                raise ValueError("Invalid upstream chain deadline")
            absolute_end = min(absolute_end, chain_deadline)
        monotonic_end = time.monotonic() + (absolute_end - time.time())
        remaining = lambda: min(monotonic_end - time.monotonic(), absolute_end - time.time())
        atomic(owner, {**attempt, "deadline": absolute_end, "pid": os.getpid(), "utc": utc(), "plan_sha256": plan_sha})
        if attempt.get("plan_sha256", plan_sha) != plan_sha:
            raise RuntimeError("Owner receipt has a different plan")
        rows = replay(package, plan, plan_sha)
        left = len(plan["tasks"]) - len(rows)
        if left:
            budget = series_budget(plan, remaining(), plan["startup_s"])
            if plan["stage"] == "pilot":
                priors = prior_rows(root, plan, "short")
                if len(priors) != 1:
                    raise RuntimeError("Pilot requires exactly one completed bounded run")
                expected_preparation = plan.get("preparation_sha256")
                if expected_preparation and preparation_sha256(priors[0]) != expected_preparation:
                    raise RuntimeError("E-02 preparation SHA disagrees with the linked short receipt")
                early_reject(guard_row(priors[0]), phase_bind=plan.get("phase_bind"), **budget)
            elif plan["stage"] == "main":
                reference_nll = plan.get("reference_nll")
                priors = prior_rows(root, plan, "bounded" if reference_nll else "pilot")
                timing = [guard_row(row) for row in priors]
                if reference_nll:
                    # The verified fixed targets vary in cardinality. The admission envelope uses their actual wall times.
                    timing = [{**row, "tokens": plan["required_tokens"]} for row in timing]
                admitted = admit(timing, **{**budget, "tasks": left})
                atomic(package / "admission.json", {"eta_s": admitted, "utc": utc(), **budget})
        env = environment(root, package)
        for index in range(len(rows), len(plan["tasks"])):
            check_live(rows, require_match=plan["require_match"])
            case = plan["tasks"][index]
            if (root / "NO_NEW_TASKS").exists():
                raise RuntimeError("Operator disabled dispatch")
            if shutil.disk_usage(root).free < FLOOR_BYTES:
                raise RuntimeError("Disk reserve reached")
            if remaining() < plan["timeout_s"] + (plan["startup_s"] if worker is None else 0):
                raise RuntimeError("Insufficient bounded time to dispatch another example")
            atomic(pending, {"index": index, "case_id": case["case_id"], "utc": utc()})
            if worker is None:
                if "minimum_free_vram_bytes" in plan:
                    check_free_vram(package, plan["minimum_free_vram_bytes"])
                if "minimum_free_host_bytes" in plan:
                    check_free_host_memory(package, plan["minimum_free_host_bytes"])
                started = time.monotonic()
                worker = Worker(plan["command"], package, env,
                                min(remaining(), plan["startup_s"]), plan["profile_sha256"],
                                [{k: task[k] for k in ("case_id", "input_sha256")}
                                 for task in plan["tasks"]] if plan["stage"] == "smoke" else None)
                atomic(package / "worker.json",
                       {"pid": worker.proc.pid, "startup_wall_s": time.monotonic() - started,
                        "utc": utc()})
            started = time.monotonic()
            try:
                row = worker.request(case, min(remaining(), plan["timeout_s"]))
            except TimeoutError:
                row = {**{key: case[key] for key in ("case_id", "input_sha256")},
                       "stop": "timeout", "tokens": 0, "elapsed_s": time.monotonic() - started}
                worker.close()
                worker = None
            row["wall_s"] = time.monotonic() - started
            if row.get("stop") == "timeout" and worker is not None:
                worker.close()
                worker = None
            atomic(package / case_name(index), {"plan_sha256": plan_sha, "row": row, "utc": utc()})
            pending.unlink()
            rows.append(row)
            ensure_result(row, case, plan)
            check_live(rows, require_match=plan["require_match"])
            if plan["stage"] in {"short", "pilot"}:
                early_reject(guard_row(row), phase_bind=plan.get("phase_bind"),
                             **series_budget(plan, remaining(), 0))
        if plan["stage"] == "pilot":
            admit([guard_row(row) for row in rows], **series_budget(plan, remaining(), 0))
        terminal["status"] = "incomplete" if any(row["stop"] == "timeout" for row in rows) else "complete"
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        blocked_reason = str(error)
        terminal["reason"] = blocked_reason
    finally:
        if worker is not None:
            worker.close()
        terminal["receipts"] = [hashed_bytes(path)[1] for path in sorted(package.glob("case-*.json"))]
        terminal["timeouts"] = [load(path)["row"]["case_id"] for path in sorted(package.glob("case-*.json"))
                                if load(path)["row"].get("stop") == "timeout"]
        terminal["missing"] = [task["case_id"] for task in plan["tasks"][len(terminal["receipts"]):]]
        terminal["utc"] = utc()
        atomic(terminal_path, terminal)
    print(f'{plan["package_id"]} {terminal["status"]} {blocked_reason or ""}'.strip())
    return terminal["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--chain-deadline", type=float)
    args = parser.parse_args()
    root = args.root.absolute()
    if root.resolve() != root or getattr(root.lstat(), "st_file_attributes", 0) & BAD_FILE:
        raise RuntimeError("XXII root is not an ordinary local directory")
    if os.name == "nt" and root != Path("E:/MosaicXXII"):
        raise RuntimeError("Compute queue must run in E:/MosaicXXII")
    raw, plan_sha = hashed_bytes(local_path(root, args.manifest), args.sha256)
    plan = json.loads(raw)
    validate(plan)
    hashed_bytes(local_path(root, plan["protocol"]), plan["protocol_sha256"])
    hashed_bytes(local_path(root, plan["proof"]), plan["proof_sha256"])
    with lock(local_path(root, "gpu.lock")):
        package = local_path(root, str(Path("queue") / plan["package_id"]))
        package.mkdir(parents=True, exist_ok=True)
        status = run(root, package, plan, plan_sha, args.chain_deadline)
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--_worker"]:
        # Parent attaches the gate process to the kill-on-close Job first.
        cmd = json.loads(sys.stdin.buffer.readline(MAX_LINE + 1))
        raise SystemExit(subprocess.call(cmd))
    raise SystemExit(main())
