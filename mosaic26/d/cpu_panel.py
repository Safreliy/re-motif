"""Bounded CPU replay of locked Olala arms, sharing read-only layers and identical prefixes."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from . import evaluate
from .weights import HEADER_SHA, MODEL_BYTES, Ranges, sha


class LayerRanges(Ranges):
    """Retain only tensor views of the current native layer."""

    def __init__(self, path):
        super().__init__(path)
        self.views = {}
        self.read_views = 0

    def get(self, name):
        if name not in self.views:
            self.views[name] = super().get(name)
            self.read_views += 1
        return self.views[name]

    def close_layer(self):
        self.views.clear()


def rss_kib():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def groups_for_layer(parents, patch_by_arm, layer):
    groups = {}
    for arm, parent in parents.items():
        spec = patch_by_arm[arm].get(layer)
        key = None if spec is None else json.dumps(spec, sort_keys=True, separators=(",", ":"))
        parents_and_recipe = (parent, key)
        groups.setdefault(parents_and_recipe, []).append(arm)
    return [(parent, patch_by_arm[arms[0]].get(layer), arms) for (parent, _), arms in groups.items()]


def initialize(weights, tokens, arms):
    embedding = weights.get("model.embedding.weight")
    initial = [F.normalize(F.embedding(seq, embedding), dim=-1)[None] for seq in tokens]
    weights.close_layer()
    return {"layer": 0, "nodes": [initial], "parents": dict.fromkeys(arms, 0),
            "layers": {arm: [] for arm in arms}, "physical_layers": [], "session_seconds": [], "verified_ranges": {}}


def checkpoint(path, identity, state):
    pending = path.with_suffix(".tmp")
    torch.save({"identity": identity, "state": state}, pending)
    pending.replace(path)


def layer_pass(source, config, weights, windows, state, patch_by_arm, layer, root):
    nodes = []
    new_parents = {}
    used_views = weights.read_views
    physical = []
    for parent, spec, arms in groups_for_layer(state["parents"], patch_by_arm, layer):
        start = time.monotonic()
        block, routed, ledger = evaluate.make_block(source, config, weights, layer, torch.device("cpu"),
                                                     spec, root, True)
        load_seconds = time.monotonic() - start
        start = time.monotonic()
        output, routes_by_document = [], {}
        for window, current in zip(windows, state["nodes"][parent], strict=True):
            position = torch.arange(current.shape[1])
            cu_seqlens, max_seqlen = source._packed_doc_cu_seqlens(position[None], current.device)
            before = routed.route_counts.copy() if spec else None
            output.append(block(current, position_ids=position[None], cache_position=position,
                                cache_params=None, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen))
            if spec:
                document = routes_by_document.setdefault(window["doc_id"], {})
                for expert, (count, old) in enumerate(zip(routed.route_counts, before, strict=True)):
                    if count > old:
                        document[expert] = document.get(expert, 0) + count - old
        ids = spec["expert_ids"] if spec else []
        forward_seconds = time.monotonic() - start
        row = dict(layer=layer, load_seconds=load_seconds, forward_seconds=forward_seconds,
                   peak_allocated_bytes=None, slots=routed.slots, route_counts=routed.route_counts,
                   patched_slots=sum(routed.route_counts[e] for e in ids),
                   routes_by_document=routes_by_document, **ledger)
        for arm in arms:
            new_parents[arm] = len(nodes)
            state["layers"][arm].append(row)
        physical.append(dict(parent=parent, arms=arms, load_seconds=load_seconds,
                             forward_seconds=forward_seconds, patch_sha256=spec["sha256"] if spec else None))
        nodes.append(output)
        del block, routed
    weights.close_layer()
    state.update(nodes=nodes, parents=new_parents, layer=layer+1)
    state["physical_layers"].append(
        dict(layer=layer, executions=physical, mapped_tensor_views=weights.read_views-used_views,
             peak_rss_kib=rss_kib())
    )


def nll_rows(states, tokens, windows, head):
    docs = {}
    for window, seq, state in zip(windows, tokens, states, strict=True):
        first = window.get("score_from", 1)
        doc = docs.setdefault(window["doc_id"], dict(nll_sum=0.0, tokens=0))
        for offset, chunk in enumerate(seq[first:].split(16)):
            start = first-1+16*offset
            logits = F.linear(state[0, start:start+len(chunk)], head).float()
            true = logits.gather(-1, chunk[:, None]).squeeze(-1)
            doc["nll_sum"] += float((torch.logsumexp(logits, dim=-1)-true).sum(dtype=torch.float64))
            doc["tokens"] += len(chunk)
    return docs


def emit_json(path, payload):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def project_head(state, tokens, windows, head, progress_file, identity):
    nodes = sorted(set(state["parents"].values()))
    scores = {}
    elapsed = []

    def report():
        emit_json(progress_file, dict(identity=identity,
                                     completed=len(scores), total=len(nodes),
                                     node_seconds=elapsed))

    report()
    for node in nodes:
        started = time.monotonic()
        scores[node] = nll_rows(state["nodes"][node], tokens, windows, head)
        elapsed.append(time.monotonic() - started)
        report()
    return scores, elapsed


def executable_shas(plan):
    programs = {
        "mosaic26.d.evaluate", "mosaic26.d.codec", "mosaic26.d.weights",
        "mosaic23.data.collect_olala", "mosaic23.data.olala_weights",
        "mosaic23.data.open_pairs", "docs.compression.olala_probe",
    }
    programs.update(spec["factory"].split(":", 1)[0] for recipe in plan["arms"].values()
                    for spec in recipe if spec["kind"] == "surrogate")
    return {name: sha(Path(importlib.util.find_spec(name).origin)) for name in sorted(programs)}


@torch.inference_mode()
def run(args, *, test_binding=None):
    plan, windows = evaluate.validate(args)
    if plan["split"] not in ("historical_dev", "cal") and not (
            plan["split"] == "test" and test_binding is not None):
        raise ValueError("A separate CPU test seal is required")
    if any(not arm or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in arm)
           for arm in plan["arms"]):
        raise ValueError("Invalid arm ID")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["HF_MODULES_CACHE"] = str((args.output / ".hf-modules").resolve())
    started = time.monotonic()
    source, config = evaluate.source_config(args.model)
    weights = LayerRanges(args.ranges)
    tokens = [torch.tensor(w["tokens"], dtype=torch.long) for w in windows]
    patch_by_arm = {arm: {s["layer"]: s for s in specs} for arm, specs in plan["arms"].items()}
    identity = dict(plan_sha256=sha(args.plan), documents_sha256=sha(args.documents),
                    evaluator_sha256=sha(Path(evaluate.__file__)), panel_sha256=sha(Path(__file__)),
                    executables_sha256=executable_shas(plan),
                    model_header_sha256=HEADER_SHA, runtime=str(torch.__version__), threads=2,
                    tiled=True, device="cpu")
    if test_binding is not None:
        identity["test_binding"] = test_binding
    receipt = args.output / "cpu-panel-receipt.json"
    if receipt.is_file():
        complete = json.loads(receipt.read_bytes())
        expected = {arm: sha(args.output / f"{arm}.jsonl") for arm in plan["arms"]}
        if complete["identity"] != identity or complete["outputs_sha256"] != expected:
            raise ValueError("Completed CPU panel differs from its physical receipt")
        return
    save = args.output / "resume.pt"
    if save.is_file():
        saved = torch.load(save, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError("Checkpoint does not match the sealed CPU replay")
        state = saved["state"]
    else:
        if args.head_only:
            raise ValueError("Vocabulary projection requires a completed layer checkpoint")
        state = initialize(weights, tokens, plan["arms"])
    if args.head_only and state["layer"] != config.num_hidden_layers:
        raise ValueError("Vocabulary projection requires a completed layer checkpoint")
    end = min(config.num_hidden_layers, args.until_layer)
    session_start = started
    for layer in range(state["layer"], end):
        layer_pass(source, config, weights, windows, state, patch_by_arm, layer, args.plan.parent)
        if state["layer"] % args.interval == 0 or state["layer"] == end:
            now = time.monotonic()
            state["session_seconds"].append(now-session_start)
            session_start = now
            state["verified_ranges"].update({p.name: d for p, d in weights.verified.items()})
            checkpoint(save, identity, state)
            emit_json(args.output / "cpu-progress.json", {"identity": identity, "layer": state["layer"],
                      "physical_layers": state["physical_layers"], "peak_rss_kib": rss_kib()})
    if args.layers_only or state["layer"] < config.num_hidden_layers:
        return
    head_setup_start = time.monotonic()
    head = weights.get("lm_head.weight")
    head_setup_seconds = time.monotonic() - head_setup_start
    head_start = time.monotonic()
    head_startup_seconds = head_start - started if args.head_only else None
    leaves, head_node_seconds = project_head(
        state, tokens, windows, head, args.output / "cpu-head-progress.json", identity
    )
    head_seconds = time.monotonic()-head_start
    drive_seconds = sum(state["session_seconds"]) + time.monotonic()-session_start
    for arm, parent in state["parents"].items():
        rows = state["layers"][arm]
        docs = leaves[parent]
        file_ids = {spec["sha256"]: rows[spec["layer"]]["patch_file_bytes"] for spec in plan["arms"][arm]}
        removed = sum(row["removed_bf16_bytes"] for row in rows)
        patch_bytes = sum(file_ids.values())
        total = sum(row["nll_sum"] for row in docs.values())
        targets = sum(row["tokens"] for row in docs.values())
        header = dict(arm=arm, split=plan["split"], metric=evaluate.METRIC, torch=str(torch.__version__),
                      device="cpu", plan_sha256=identity["plan_sha256"], header_sha256=HEADER_SHA,
                      documents_sha256=identity["documents_sha256"], tiled=True, cpu_shared_panel=True)
        final = dict(status="complete", arm=arm, nll_sum=total, tokens=targets, ppl=math.exp(total/targets),
                     elapsed_seconds=drive_seconds, final_peak_allocated_bytes=None, cpu_peak_rss_kib=rss_kib(),
                     replaced_native_bytes=removed, patch_file_bytes=patch_bytes,
                     modeled_file_bytes=MODEL_BYTES-removed+patch_bytes)
        output = args.output / f"{arm}.jsonl"
        temporary = output.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as file:
            for row in [header, *rows, *(dict(doc_id=doc, arm=arm, **scores) for doc, scores in docs.items()), final]:
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=file)
        temporary.replace(output)
    state["verified_ranges"].update({p.name: d for p, d in weights.verified.items()})
    emit_json(receipt, dict(
        status="complete", identity=identity, peak_rss_kib=rss_kib(), response_seconds=drive_seconds,
        physical_layers=state["physical_layers"], read_range_sha256=state["verified_ranges"],
        head_executions=len(leaves), head_seconds=head_seconds,
        head_setup_seconds=head_setup_seconds, head_node_seconds=head_node_seconds,
        head_startup_seconds=head_startup_seconds,
        outputs_sha256={arm: sha(args.output / f"{arm}.jsonl") for arm in plan["arms"]},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("documents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--interval", type=int, choices=range(1, 37), default=3)
    parser.add_argument("--until-layer", type=int, choices=range(1, 37), default=36)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--layers-only", action="store_true",
                       help="Save the layer checkpoint without starting the vocabulary projection.")
    stage.add_argument("--head-only", action="store_true",
                       help="Project only a completed layer checkpoint.")
    args = parser.parse_args()
    args.freeze = None
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
