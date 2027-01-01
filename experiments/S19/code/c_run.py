"""Shared C evaluation pipeline on dev or on the authorized single holdout pass."""
from gzip import GzipFile
import json
from pathlib import Path
from time import monotonic

from a_inputs import INPUT_SHA, digest
from c_router import B_LOCK, B_PATCHES, B_PROTOCOL, FAMILIES, HERE, PROTOCOL, decode, freeze

EVAL_SOURCES = (
    "a_inputs.py", "b_codec.py", "b_data.py", "b_stats.py",
    "c_eval.py", "c_router.py", "c_run.py", "c_score.py", "c_stats.py",
)
DOCUMENT_FORMAT = "c-document-cells-v1"


def read_json(path):
    return json.loads(path.read_bytes())


def source_hashes():
    sources = {name: digest((HERE / name).read_bytes()) for name in EVAL_SOURCES}
    b_sources = read_json(B_LOCK)["eval_source_sha256"]
    for name in ("a_inputs.py", "b_codec.py", "b_data.py", "b_stats.py"):
        if sources[name] != b_sources[name]:
            raise ValueError(f"C did not import the locked B dependency {name}")
    return sources


def relative(path, scratch):
    return path.relative_to(scratch).as_posix()


def entry(path, scratch):
    raw = path.read_bytes()
    return {"scratch_relative_path": relative(path, scratch), "sha256": digest(raw), "bytes": len(raw)}


def publish_router(path, raw):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)
    if path.read_bytes() != raw:
        raise ValueError("C router was not correctly restored from disk")


def write_documents(path, grid):
    cells = sorted(grid)
    document_rows = {}
    for index, cell in enumerate(cells):
        for row in grid[cell]["documents"]:
            key = row["document_sha256"], row["group_sha256"]
            document_rows.setdefault(key, []).append((index, row["target_bytes"], row["nll_sum"]))
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("xb") as stream, GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as zipped:
        header = {"format": DOCUMENT_FORMAT, "cells": cells}
        zipped.write((json.dumps(header, separators=(",", ":")) + "\n").encode("ascii"))
        for (document, group), records in sorted(document_rows.items()):
            line = [document, group, records]
            zipped.write((json.dumps(line, separators=(",", ":")) + "\n").encode("ascii"))
    temporary.replace(path)
    return sum(map(len, document_rows.values()))


def locked_dependencies(cfg, frozen):
    current = {"input_sha256": INPUT_SHA, "protocol_sha256": digest(PROTOCOL.read_bytes()),
               "b_lock_sha256": cfg["b_lock_sha256"], "b_patches_sha256": cfg["b_patches_sha256"],
               "eval_source_sha256": source_hashes()}
    if frozen is not None:
        if frozen.get("locked_for_shared_eval") is not True or any(frozen.get(k) != v for k, v in current.items()):
            raise ValueError("C lock differs from the selected protocol, sources, or B patches")
        for field, file in (("dev_summary_sha256", "c_summary.json"),
                            ("dev_documents_sha256", "c_dev_docs.jsonl.gz")):
            if digest((HERE / file).read_bytes()) != frozen[field]:
                raise ValueError(f"C dev receipt differs from its lock: {file}")
    return current


def verify_routers(cfg, scratch, frozen):
    from b_codec import checked_read

    expected_seeds = {str(seed) for seed in cfg["seeds"]}
    if set(frozen["routers"]) != expected_seeds or set(frozen["thresholds_per_mille"]) != set(FAMILIES):
        raise ValueError("Invalid C routes or thresholds")
    paths = {}
    for seed, by_family in frozen["routers"].items():
        if set(by_family) != set(FAMILIES):
            raise ValueError("C family is missing from the frozen manifest")
        paths[int(seed)] = {}
        for family, item in by_family.items():
            router = decode(checked_read(item, scratch), cfg, family)
            threshold = frozen["thresholds_per_mille"][family]
            if threshold not in cfg["thresholds_per_mille"] or router.threshold_milli != threshold:
                raise ValueError("C router header does not contain its frozen threshold")
            paths[int(seed)][family] = scratch / item["scratch_relative_path"]
    return paths


def evaluate(cfg, scratch, output, docs, frozen=None, shared_lock=None):
    from b_codec import AddressSwitcher, checked_read
    from b_data import build_panels
    from c_score import (bundles, causal_invariants, collect_losses, episode_sets, panel_audit, predict,
                         route_integrity, stress_costs, summarize_seed, threshold_search)
    from c_stats import summarize
    from runtime_s17 import atomic_json, guard, scratch_dir

    started = monotonic()
    if output.exists() or docs.exists():
        raise FileExistsError("C report path already exists")
    sources = locked_dependencies(cfg, frozen)
    out = scratch_dir(scratch, "s19-c")
    if shared_lock is None:
        fit_path = out / "fit-main.json"
        fit = read_json(fit_path)
        if (fit["mode"] != "main" or fit["input_sha256"] != INPUT_SHA
                or fit["protocol_sha256"] != sources["protocol_sha256"]
                or [part["seed"] for part in fit["fits"]] != cfg["seeds"]):
            raise ValueError("C fit receipt is from a different protocol")
        fit_sha = digest(fit_path.read_bytes())
        fit["pilot_train_only_fit"] = read_json(out / "fit-pilot.json")
        routers = {seed: {family: out / f"candidate-{family}-{seed}.router" for family in FAMILIES}
                   for seed in cfg["seeds"]}
        for part in fit["fits"]:
            for family, value in part["families"].items():
                raw = routers[part["seed"]][family].read_bytes()
                if digest(raw) != value["candidate_sha256"] or len(raw) != value["router_bytes"]:
                    raise ValueError("C candidate router differs from the fit receipt")
        once = None
    else:
        fit, fit_sha = None, None
        routers = verify_routers(cfg, scratch, frozen)
        b = read_json(B_PATCHES)
        for record in b["seeds"].values():
            checked_read(record["base"], scratch)
            for patch in record["patches"].values():
                checked_read(patch, scratch)
        once = scratch / ("s19-c-holdout-" + shared_lock[1])
        once.mkdir(mode=0o700, exist_ok=False)
        atomic_json(once / "started.json", {"c_lock_sha256": digest((HERE / "c_lock.json").read_bytes()),
                                          "shared_lock_sha256": shared_lock[1]})
    b_cfg = read_json(B_PROTOCOL)
    train, panels, audit = build_panels(b_cfg, shared_lock)
    width = cfg["prefix_bytes"]
    eval_prefixes = {row[:width].tobytes() for panel in panels.values() for row in panel.values}
    eval_targets = {row[width:].tobytes() for panel in panels.values() for row in panel.values}
    prefix_audit = {
        domain: len(eval_prefixes & {row[:width].tobytes() for row in panel.values})
        for domain, panel in train.items()
    }
    target_audit = {
        domain: len(eval_targets & {row[width:].tobytes() for row in panel.values})
        for domain, panel in train.items()
    }
    del train
    sets = episode_sets(panels, cfg)
    del panels
    losses, predictions, checks, score_seconds = {}, {}, {}, {}
    for seed in cfg["seeds"]:
        start_seed = monotonic()
        base, patches, _ = bundles(seed, scratch)
        switcher = AddressSwitcher(base, patches)
        checks[str(seed)] = route_integrity(seed, switcher, scratch, sets["pure"].values)
        losses[seed] = collect_losses(sets, cfg, switcher)
        predictions[seed] = {}
        prediction_seconds = {}
        for scenario, episodes in sets.items():
            predictions[seed][scenario], prediction_seconds[scenario] = {}, {}
            for family, path in routers[seed].items():
                router = decode(path.read_bytes(), cfg, family)
                estimates, seconds = predict(router, episodes.values)
                predictions[seed][scenario][family] = estimates
                prediction_seconds[scenario][family] = seconds
        score_seconds[str(seed)] = {"all_route_collection_seconds": monotonic() - start_seed,
                                    "prefix_prediction_seconds": prediction_seconds, "resources": guard()}
        print({"seed": seed, "scored_panels": list(sets), "elapsed_s": monotonic() - started}, flush=True)

    if frozen is None:
        search, best_constant, constants = threshold_search(
            cfg, sets["pure"], {seed: losses[seed]["pure"] for seed in cfg["seeds"]},
            {seed: predictions[seed]["pure"] for seed in cfg["seeds"]})
        thresholds = {family: row["selected"]["threshold_per_mille"] for family, row in search.items()}
        paid_paths, paid_entries = {}, {}
        for seed, by_family in routers.items():
            paid_paths[seed], paid_entries[str(seed)] = {}, {}
            for family, path in by_family.items():
                raw = freeze(path.read_bytes(), cfg, family, thresholds[family])
                paid = out / f"frozen-{family}-{seed}-{thresholds[family]}.router"
                publish_router(paid, raw)
                paid_paths[seed][family] = paid
                paid_entries[str(seed)][family] = entry(paid, scratch)
    else:
        thresholds, best_constant = frozen["thresholds_per_mille"], frozen["constant_dev_profile"]
        paid_paths, paid_entries = routers, frozen["routers"]
        search, constants = None, None

    grid, timing = {}, {}
    for seed in cfg["seeds"]:
        checks[str(seed)]["causality"] = {
            family: causal_invariants(decode(path.read_bytes(), cfg, family), sets["pure"])
            for family, path in paid_paths[seed].items()
        }
        scored = summarize_seed(sets, losses[seed], predictions[seed], cfg, best_constant, thresholds)
        grid.update({(seed, view, mode): result for (view, mode), result in scored.items()})
        # The dev run pays deployment and emits decision timing. Holdout only scores the frozen policies.
        if frozen is None:
            timing[str(seed)] = stress_costs(seed, scratch, paid_paths[seed], cfg, sets["stress"],
                                             losses[seed]["stress"])
    aggregate = summarize(grid, cfg)
    count = write_documents(docs, grid)
    doc_hash = digest(docs.read_bytes())
    result = {
        "split": "eval" if shared_lock else "dev", **sources,
        "shared_lock_sha256": shared_lock[1] if shared_lock else None,
        "thresholds_per_mille": thresholds, "constant_dev_profile": best_constant,
        "router_packages": paid_entries, "threshold_search": search, "constant_dev_macro_bpb": constants,
        "target_definition": {"prefix_bytes": width, "pure_target_bytes_per_episode":
                              cfg["pure_window_bytes"] - width, "stress_target_bytes_per_decision":
                              cfg["stress_target_bytes"]},
        "exact_window_audit": audit, "train_unique_prefix_matches_with_scored": prefix_audit,
        "train_unique_target_suffix_matches_with_scored": target_audit,
        "panels": panel_audit(sets, cfg), "fit": fit, "fit_receipt_sha256": fit_sha,
        "score_seconds": score_seconds, "deployment_timing": timing, "invariants": checks,
        "documents_format": DOCUMENT_FORMAT, "documents_sha256": doc_hash, "document_rows": count, **aggregate,
        "elapsed_seconds": monotonic() - started, "resources": guard(),
    }
    if shared_lock:
        result["c_lock_sha256"] = digest((HERE / "c_lock.json").read_bytes())
    atomic_json(output, result)
    if once is not None:
        atomic_json(once / "completed.json", {"report_sha256": digest(output.read_bytes()),
                                             "documents_sha256": doc_hash, "document_rows": count})
    return {"locked_for_shared_eval": True, **sources, "routers": paid_entries,
            "thresholds_per_mille": thresholds, "constant_dev_profile": best_constant,
            "selection_rule": cfg["selection"], "dev_summary_sha256": digest(output.read_bytes()),
            "dev_documents_sha256": doc_hash, "fit_receipt_sha256": fit_sha}
