"""Bind and run an independently approved, local-only Olala CPU holdout."""
import argparse
import fcntl
import importlib.util
import json
from pathlib import Path, PureWindowsPath

import torch

from . import cpu_panel
from .canonical_codec import SCHEMA as CANONICAL_SCHEMA, payload_hash
from .documents import TOKENIZER_SHA, WINDOW_TOKENS
from .evaluate import METRIC, REVISION
from .freeze import recipe, write
from .onsite_eval import verify_release
from .weights import HEADER_SHA, sha

SCHEMA = "mosaic26-olala-cpu-release-v1"
BINDING_SCHEMA = "mosaic26-olala-cpu-binding-v1"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def checked(path, digest, label):
    require(sha(path) == digest, f"{label} SHA mismatch")
    return read(path)


def identity(plan):
    modules = set(cpu_panel.executable_shas(plan)) | {
        "mosaic26.d.cpu_holdout",
        "mosaic26.d.cpu_panel", "mosaic26.d.documents", "mosaic26.d.freeze",
        "mosaic26.d.onsite_eval", "mosaic26.d.canonical_codec",
    }
    files = {module: Path(importlib.util.find_spec(module).origin).resolve()
             for module in sorted(modules)}
    hashes = {module: sha(path) for module, path in files.items()}
    code = {module.replace(".", "/") + ".py": digest for module, digest in hashes.items()}
    execution = dict(backend="cpu", torch=str(torch.__version__), threads=2, interop_threads=1,
                     tiled=True, tile=64, metric=METRIC, model_header_sha256=HEADER_SHA)
    return execution, code, {str(path): hashes[module] for module, path in files.items()}


def release_for(args):
    release = checked(args.release, args.release_sha, "C release")
    require(release["schema"] == SCHEMA and release["operator"] == "C"
            and release["status"] == "approved_local_cpu", "Authorized local CPU release from C required")
    require(release["test"]["documents"] == 24 and release["test"]["prefix_tokens"] == WINDOW_TOKENS
            and release["test"]["score_from"] == 1
            and release["test"]["targets"] == 24 * (WINDOW_TOKENS - 1),
            "Approved scoring geometry differs")
    for name in ("cpu_grouped_dev", "cpu_cal_native", "cpu_cal_a", "cpu_head_72", "cpu_eta"):
        digest = release["evidence_sha256"][name]
        require(isinstance(digest, str) and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest), f"Missing {name} evidence SHA")
    return release


def approved_sources(args, release):
    selections = release["selections"]
    canonical = release["canonical"]
    test = release["test"]
    digests = dict(native_selection=selections["native_sha256"], a_selection=selections["a_sha256"],
                   approval=selections["c_approval_sha256"], split_receipt=test["split_receipt_sha256"],
                   canonical_manifest=canonical["manifest_sha256"], canonical_windows=canonical["windows_receipt_sha256"],
                   canonical_local=canonical["local_receipt_sha256"], source_manifest=test["manifest_sha256"],
                   local_inventory=release["local_inventory_sha256"])
    inputs = {name: checked(getattr(args, name), digest, name) for name, digest in digests.items()}
    a, native = inputs["a_selection"], inputs["native_selection"]
    for family, selected in (("native", native), ("a", a)):
        verify_release(args.approval, getattr(args, f"{family}_selection"), args.split_receipt)
        original = checked(getattr(args, f"{family}_plan"), selected["cal_plan_sha256"], f"{family} CUDA plan")
        require(original["split"] == "cal" and original["revision"] == REVISION
                and original["metric"] == selected["metric"] == METRIC
                and original["executables_sha256"] == selected["code_sha256"],
                f"{family} calibration plan differs from CUDA selection")
        inputs[f"{family}_plan"] = original
    require(len(native["arms"]) == 13 and len(a["arms"]) == 10
            and native["arms"]["native"] == a["arms"]["native"] == []
            and set(native["arms"]) & set(a["arms"]) == {"native"}, "Unexpected joint arm roster")
    ordered = [*native["arms"], *(name for name in a["arms"] if name != "native")]
    require(release["arm_order"] == ordered, "Arm order differs from CUDA selections")
    manifest, windows, local = (inputs[name] for name in
                               ("canonical_manifest", "canonical_windows", "canonical_local"))
    require(manifest["schema"] == windows["schema"] == local["schema"] == CANONICAL_SCHEMA
            and manifest["native_selection_sha256"] == sha(args.native_selection)
            and manifest["approval_sha256"] == sha(args.approval)
            and windows["side"] == "windows" and local["side"] == "reconstructed"
            and windows["manifest_sha256"] == local["manifest_sha256"] == sha(args.canonical_manifest),
            "Canonical payload evidence differs from the approved CUDA selection")
    return inputs


def local_arms(args, inputs, release):
    manifest = {entry["filename"]: entry for entry in inputs["canonical_manifest"]["patches"]}
    windows = inputs["canonical_windows"]["results"]
    local = inputs["canonical_local"]["results"]
    inventory = inputs["local_inventory"]
    require(len(manifest) == 21 and set(manifest) == set(windows) == set(local)
            and len(inventory["native"]) == 21 and len(inventory["a"]) == 9, "Wrong archive coverage")
    checked_archives = {}
    arms = {}
    for name in release["arm_order"]:
        family = "native" if name in inputs["native_selection"]["arms"] else "a"
        original = inputs[f"{family}_plan"]["arms"][name]
        require(recipe(original) == inputs[f"{family}_selection"]["arms"][name],
                f"CUDA recipe differs for {name}")
        mapped = []
        for spec in original:
            approved = spec["sha256"]
            filename = PureWindowsPath(spec["artifact"]).name
            path = (getattr(args, f"{family}_root") / filename).resolve()
            entry = inventory[family][filename]
            physical = entry["archive_sha256"]
            if (family, filename) not in checked_archives:
                require(sha(path) == physical, f"Local archive SHA mismatch: {filename}")
                if family == "native":
                    canonical = entry["canonical_sha256"]
                    require(entry["windows_archive_sha256"] == manifest[filename]["windows_sha256"]
                            == windows[filename]["physical_sha256"] == local[filename]["windows_sha256"] == approved
                            and local[filename]["physical_sha256"] == physical
                            and entry["recipe_sha256"] == manifest[filename]["recipe_sha256"]
                            == windows[filename]["recipe_sha256"] == local[filename]["recipe_sha256"]
                            and windows[filename]["canonical_sha256"] == local[filename]["canonical_sha256"] == canonical
                            and payload_hash(path)["canonical_sha256"] == canonical,
                            f"Canonical archive mismatch: {filename}")
                else:
                    require(physical == approved, f"A archive SHA mismatch: {filename}")
                checked_archives[family, filename] = approved
            require(checked_archives[family, filename] == approved,
                    f"Conflicting CUDA archive SHA: {filename}")
            mapped.append({**spec, "artifact": str(path), "sha256": physical})
        arms[name] = mapped
    require(set(checked_archives) == {(family, filename) for family in ("native", "a")
                                      for filename in inventory[family]}, "Wrong archive coverage")
    return arms


def check_windows(path, digest, release):
    docs = checked(path, digest, "Local tokenized windows")
    test = release["test"]
    require(docs["split"] == "test" and docs["source_sha256"] == test["source_sha256"]
            and docs["manifest_sha256"] == test["manifest_sha256"]
            and docs["tokenizer_sha256"] == test["tokenizer_sha256"] == TOKENIZER_SHA,
            "Window provenance differs from C approval")
    windows = docs["windows"]
    require(len(windows) == len({w["doc_id"] for w in windows}) == test["documents"]
            and all(w["window_id"] == f"{w['doc_id']}-0" and w["score_from"] == test["score_from"]
                    and len(w["tokens"]) == test["prefix_tokens"] for w in windows),
            "Test window geometry differs")
    return docs


def bind(args):
    release = release_for(args)
    inputs = approved_sources(args, release)
    arms = local_arms(args, inputs, release)
    execution, code, code_files = identity({"arms": arms})
    require(execution == release["execution"] and code == release["code_sha256"],
            "CPU runtime or code differs from C release")

    test = inputs["approval"]["test"]
    seal = inputs["split_receipt"]
    document_ids = [doc for doc, _ in inputs["source_manifest"]["docs"]]
    approved_test = release["test"]
    require(approved_test["manifest_sha256"] == test["manifest_sha256"]
            and len(document_ids) == len(set(document_ids)) == test["documents"] == 24
            and test["sha256"] == seal["splits"]["test"]["sha256"] == approved_test["source_sha256"]
            and inputs["a_selection"]["tokenizer_sha256"] == inputs["native_selection"]["tokenizer_sha256"]
            == approved_test["tokenizer_sha256"] == TOKENIZER_SHA
            and code["mosaic26/d/documents.py"] == inputs["approval"]["tokenizer_script_sha256"]
            == approved_test["tokenizer_script_sha256"],
            "Source manifest or tokenizer differs from the independent approval")
    docs = check_windows(args.documents, args.documents_sha, release)
    require(docs["protocol"] == seal["protocol"] and [w["doc_id"] for w in docs["windows"]] == document_ids,
            "Test article order differs from C manifest")
    require(not args.plan.exists() and not args.binding.exists(), "Use fresh plan and binding paths")
    write(args.plan, dict(revision=REVISION, metric=METRIC, documents_sha256=args.documents_sha,
                          split="test", arms=arms, device="cpu", tiled=True))
    write(args.binding, dict(schema=BINDING_SCHEMA, release_sha256=args.release_sha, plan_sha256=sha(args.plan),
                             documents_sha256=args.documents_sha, metric=METRIC, header_sha256=HEADER_SHA,
                             code_sha256=code_files))
    print(sha(args.binding))


def run(args):
    release = release_for(args)
    binding = checked(args.binding, args.binding_sha, "CPU binding")
    require(binding["schema"] == BINDING_SCHEMA and binding["release_sha256"] == args.release_sha
            and binding["metric"] == METRIC and binding["header_sha256"] == HEADER_SHA,
            "CPU binding differs from the approved release")
    plan = checked(args.plan, binding["plan_sha256"], "CPU plan")
    execution, code, code_files = identity(plan)
    require(plan["split"] == "test" and plan["device"] == "cpu" and plan["tiled"] is True
            and list(plan["arms"]) == release["arm_order"]
            and execution == release["execution"] and code == release["code_sha256"]
            and code_files == binding["code_sha256"],
            "CPU plan order, runtime or executable set differs from C release")
    require(sha(args.documents) == binding["documents_sha256"] == plan["documents_sha256"],
            "Local tokenized windows differ from the CPU binding")
    check_windows(args.documents, binding["documents_sha256"], release)
    args.freeze = args.binding
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.output / ".cpu-panel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cpu_panel.run(args, test_binding={"release_sha256": args.release_sha,
                                          "binding_sha256": args.binding_sha})


def describe(args):
    native = read(args.native_selection)["arms"]
    a = read(args.a_selection)["arms"]
    arms = {**native, **{name: specs for name, specs in a.items() if name != "native"}}
    execution, code, _ = identity({"arms": arms})
    print(json.dumps(dict(arm_order=list(arms), execution=execution, code_sha256=code), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("describe")
    profile.add_argument("--native-selection", type=Path, required=True)
    profile.add_argument("--a-selection", type=Path, required=True)
    binder = commands.add_parser("bind")
    replay = commands.add_parser("run")
    for command in (binder, replay):
        for name in ("release", "plan", "binding", "documents"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--release-sha", required=True)
    for name in ("native_selection", "a_selection", "native_plan", "a_plan", "approval",
                 "split_receipt", "canonical_manifest", "canonical_windows", "canonical_local",
                 "source_manifest", "local_inventory", "native_root", "a_root"):
        binder.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    binder.add_argument("--documents-sha", required=True)
    replay.add_argument("--binding-sha", required=True)
    for name in ("model", "ranges", "output"):
        replay.add_argument(f"--{name}", type=Path, required=True)
    replay.add_argument("--interval", type=int, choices=range(1, 37), default=3)
    replay.add_argument("--until-layer", type=int, choices=range(1, 37), default=36)
    stage = replay.add_mutually_exclusive_group(required=True)
    stage.add_argument("--layers-only", action="store_true")
    stage.add_argument("--head-only", action="store_true")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args = parser.parse_args()
    {"describe": describe, "bind": bind, "run": run}[args.command](args)


if __name__ == "__main__":
    main()
