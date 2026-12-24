"""Independent, functional loader of B checkpoints. Writes no corpus data."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(x, state, prefix):
    return F.layer_norm(x, (x.shape[-1],), state[prefix + "weight"], state[prefix + "bias"])


def alignment(x, state, prefix):
    if prefix + "up.weight" not in state:
        return x
    return x + F.linear(F.linear(x, state[prefix + "down.weight"]), state[prefix + "up.weight"])


def tree_project(x, state, prefix, layer, off, consumers, probe):
    if prefix + "weight" in state:
        return F.linear(x, state[prefix + "weight"])
    local = prefix + "local_rows"
    if "alignment" not in off:
        x = alignment(x, state, prefix + "U.")
    global_id = "interlayer_bank.global_rows"
    if global_id in state:
        stage = f"interlayer_bank.stage_rows.{layer // 2}"
        ids = (global_id, stage, local)
        mats = []
        for name, part in zip(ids, ("global", "stage", "local")):
            matrix = state[name]
            if probe is not None:
                # A differentiable identity records contributions per real invocation.
                matrix = matrix.view_as(matrix)
                probe[name].append(matrix)
            consumers[name].add(layer)
            mats.append(torch.zeros_like(matrix) if part in off else matrix)
        out = F.linear(x, torch.cat(mats))
    else:
        consumers[local].add(layer)
        out = F.linear(x, state[local])
    return alignment(out, state, prefix + "V.") if "alignment" not in off else out


def reconstruct(tokens, state, config, off=(), consumers=None, probe=None, route_hits=None):
    """Pure functional forward from named tensors, including separate attention."""
    kind = config["kind"]
    consumers = defaultdict(set) if consumers is None else consumers
    x = F.embedding(tokens, state["emb.weight"]) + state["pos"][:tokens.shape[-1]]
    for layer in range(config["layers"]):
        prefix = f"blocks.{layer}."
        qkv = F.linear(normalize(x, state, prefix + "ln."), state[prefix + "qkv.weight"])
        q, k, v = [part.reshape(*x.shape[:2], -1, 64).transpose(1, 2)
                   for part in qkv.chunk(3, dim=-1)]
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(h.transpose(1, 2).reshape_as(x), state[prefix + "out.weight"])
        f = prefix + "ff."
        z = normalize(x, state, prefix + "pre.")
        up = F.silu(F.linear(z, state[f + "up.weight"]))
        if kind == "dense":
            x = x + F.linear(up, state[f + "down.weight"])
            continue
        scores = F.linear(z, state[f + "router.weight"]).float()
        values, ids = scores.topk(2, dim=-1)
        route = torch.zeros_like(scores).scatter(-1, ids, values.softmax(-1))
        if route_hits is not None and f + "spec.mask" in state:
            hits = (route > 0).sum(dim=(0, 1))
            route_hits[layer] = route_hits.get(layer, 0) + hits
        if f + "recipe" in state:
            scale = config.get("scale", 38)
            tree_width = {32: 8, 38: 10, 48: 13}
            mid_width = {32: 9, 38: 11, 48: 14}
            width = (tree_width if kind in ("tree", "full") else mid_width)[scale] * config["d"] // 32
            shared, private = up.split((12 * width, up.shape[-1] - 12 * width), dim=-1)
            raw = list(shared.split(width, dim=-1))
            branches = [torch.zeros_like(part) for part in raw] if "mid" in off else raw.copy()
            if kind in ("tree", "full") and "tree" not in off:
                h = raw[0]
                for step in range(config["depth"]):
                    inp = h + raw[step + 1]
                    h = F.silu(tree_project(inp, state, f + "node.", layer, off, consumers, probe))
                    if config["link"] == "residual":
                        h = h + inp
                    elif config["link"] == "gated":
                        h = h * inp.sigmoid()
                    branches[8 + step] = branches[8 + step] + h
            recipe = state[f + "recipe"]
            diff = torch.zeros_like(recipe)
            if f + "spec.delta" in state and "specialization" not in off:
                diff = state[f + "spec.mask"] * state[f + "spec.delta"]
            features = torch.stack(branches, dim=-2)
            if config.get("halves") and kind in ("spec", "full"):
                recipe = torch.stack((recipe + diff, recipe - diff), dim=-1).flatten(1)
                features = features.flatten(-2).unflatten(-1, (24, -1))
            else:
                recipe = recipe + diff
            if "scale" in config:
                coefficients = recipe[ids].float() * values.softmax(-1).float().unsqueeze(-1)
                mix = coefficients.sum(dim=-2).unsqueeze(-1)
                common = (features.float() * mix).to(up.dtype).flatten(-2)
            else:
                mix = (route @ recipe).to(up.dtype).unsqueeze(-1)
                common = (features * mix).flatten(-2)
        else:
            private = up
        private = (private.unflatten(-1, (4, -1)) *
                   (route * 2).to(up.dtype).unsqueeze(-1)).flatten(-2)
        if f + "recipe" in state:
            private = torch.cat((common, private), dim=-1)
        x = x + F.linear(private, state[f + "down.weight"])
    return F.linear(normalize(x, state, "norm."), state["emb.weight"])


def nll_sum(logits, targets):
    return F.cross_entropy(logits.flatten(0, -2).float(), targets.flatten(), reduction="sum")


def documents(path, limit, length, device):
    catalog = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != catalog["sha256"]:
        raise ValueError("Corpus SHA mismatch")
    with path.open("rb") as f:
        for i, (sha, n) in enumerate(catalog["docs"][:limit]):
            payload = f.read(n)
            if hashlib.sha256(payload).hexdigest() != sha or (n - 1) % length:
                raise ValueError(f"Incorrect document SHA or length at index {i}")
            v = torch.tensor(list(payload), device=device, dtype=torch.long)
            yield sha, v[:-1].reshape(-1, length), v[1:].reshape(-1, length)


def specialization_state(record, state, route_hits):
    """Match learned correction IDs in the checkpoint to accepted ledger events."""
    accepted = []
    for row in record:
        if "restart" in row:
            accepted = [event for event in accepted if event["step"] <= row["restart"]]
        elif "edit" in row:
            accepted.append(row["edit"])
    logged = {event["layer"]: event["active"] for event in accepted}
    layers = []
    for layer, hits in sorted(route_hits.items()):
        prefix = f"blocks.{layer}.ff.spec."
        mask, delta = state[prefix + "mask"], state[prefix + "delta"]
        active = mask.flatten().nonzero().flatten().tolist()
        values = delta.flatten().tolist()
        if active != logged.get(layer, []):
            raise ValueError(f"Saved specialized edges disagree with the journal at layer {layer}")
        width = mask.shape[-1]
        hits = hits.tolist()
        entries = []
        for edge_id in active:
            consumer, group = divmod(edge_id, width)
            entries.append({"id": edge_id, "consumer": consumer, "group": group,
                            "gain_delta": values[edge_id], "selected_cal_tokens": hits[consumer]})
        layers.append({"layer": layer, "edges": entries, "route_hits": hits})
    return layers


def validate_freeze(args, weight_sha, producer_log_sha):
    if args.freeze is None:
        return None, None
    if not args.candidate or not args.freeze_sha:
        raise ValueError("Frozen test evaluation needs --candidate and --freeze-sha")
    freeze_sha = digest(args.freeze)
    if freeze_sha != args.freeze_sha:
        raise ValueError("Freeze digest does not match the authorized release")
    manifest = json.loads(args.freeze.read_bytes())
    if manifest["protocol"] != "mosaic26-equal-byte-freeze-r1":
        raise ValueError("Unsupported test freeze")
    if manifest["artifacts"]["evaluator"]["sha256"] != digest(Path(__file__)):
        raise ValueError("Evaluator code SHA differs from the freeze")
    if args.candidate not in manifest["test_candidates"]:
        raise ValueError("Candidate was not frozen for test")
    selected = [run for run in manifest["runs"] if run["candidate"] == args.candidate
                and run["weight_sha256"] == weight_sha and run["log_sha256"] == producer_log_sha]
    if len(selected) != 1:
        raise ValueError("Checkpoint or log SHA differs from the freeze")
    candidate_seeds = manifest.get("test_candidate_seeds", {})
    if candidate_seeds and selected[0]["seed"] not in candidate_seeds[args.candidate]:
        raise ValueError("Seed was not frozen for this test candidate")
    test = manifest["data"]["test"]
    if args.docs != test["documents"]:
        raise ValueError("Test requires the complete frozen article panel")
    mode = manifest.get("test_execution", "producer")
    if mode == "cpu_fp32":
        if args.device != "cpu" or args.precision != "fp32":
            raise ValueError("Use the frozen CPU FP32 test mode")
    elif mode != "producer" or args.precision != "producer":
        raise ValueError("Use the frozen producer precision")
    if digest(args.corpus.with_suffix(".json")) != test["manifest_sha256"]:
        raise ValueError("Test document manifest SHA differs from the freeze")
    if digest(args.corpus) != test["sha256"]:
        raise ValueError("Test corpus SHA differs from the freeze")
    return freeze_sha, selected[0]


def audit(args):
    record = [json.loads(line) for line in args.log.read_text().splitlines() if line.strip()]
    meta, end = record[0], record[-1]
    weight_sha = digest(args.weights)
    if weight_sha != end["sha256"] or args.weights.stat().st_size != end["disk"]:
        raise ValueError("Weights disagree with the producer log")
    log_sha = digest(args.log)
    freeze_sha, frozen_run = validate_freeze(args, weight_sha, log_sha)
    if frozen_run is None and digest(args.corpus) != meta["cal_sha"]:
        raise ValueError("Corpus differs from producer cal. Frozen test requires --freeze.")
    packed = torch.load(args.weights, map_location=args.device, weights_only=True)
    state, config = packed["model"], packed["config"]
    step = next(row for row in reversed(record) if "tokens" in row)
    if config != meta["config"] or packed["step"] != step["step"] or packed["seed"] != int(meta["args"]["seed"]):
        raise ValueError("Checkpoint metadata disagree with producer log")
    if frozen_run is not None and step["step"] != frozen_run.get("target_steps", step["step"]):
        raise ValueError("Checkpoint horizon differs from the freeze")
    unique = sum(t.numel() for name, t in state.items()
                 if not name.endswith((".spec.mask", ".spec.score")))
    if unique != end["unique"] or unique != meta["params"]:
        raise ValueError(f"Unexpected parameter count: {unique}")
    producer_precision = "bf16" if meta["args"]["device"] == "cuda" else "fp32"
    precision = producer_precision if args.precision == "producer" else args.precision
    amp = precision == "bf16"
    device_type = torch.device(args.device).type
    sequence = [row for row in record if "tokens" in row]
    batch_windows = int(meta["args"]["batch"])
    batch_length = batch_windows * config["length"]
    if any(row["tokens"] != row["step"] * batch_length for row in sequence):
        raise ValueError("Training byte counter disagrees with step and batch")
    records, interventions = [], defaultdict(list)
    consumers = defaultdict(set)
    diagnostics = frozen_run is None and not args.score_only
    route_hits = {} if diagnostics else None
    toggles = []
    if config["kind"] in ("mid", "tree", "spec", "full"):
        toggles.append("mid")
    if config["kind"] in ("tree", "full"):
        toggles.append("tree")
    if config["kind"] in ("spec", "full"):
        toggles.append("specialization")
    if "interlayer_bank.global_rows" in state:
        toggles += ["global", "stage", "local"]
    if any(".U.up.weight" in key for key in state):
        toggles.append("alignment")
    if not diagnostics:
        toggles = []
    panel = list(documents(args.corpus, args.docs, config["length"], args.device))
    if not panel:
        raise ValueError("No documents audited")
    inputs = torch.cat([x for _, x, _ in panel]).split(batch_windows)
    targets = torch.cat([y for _, _, y in panel]).split(batch_windows)
    losses = []
    with torch.no_grad(), torch.autocast(device_type, dtype=torch.bfloat16, enabled=amp):
        for x, y in zip(inputs, targets):
            logits = reconstruct(x, state, config, consumers=consumers, route_hits=route_hits)
            losses.append(F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none"))
        if toggles:
            _, first_x, first_y = panel[0]
            baseline = reconstruct(first_x, state, config)
            baseline_nll = nll_sum(baseline, first_y).item()
            for toggle in toggles:
                alternate = reconstruct(first_x, state, config, off=(toggle,))
                interventions[toggle].append({
                    "max_logit_delta": (baseline - alternate).abs().max().item(),
                    "delta_nll": (nll_sum(alternate, first_y).item() - baseline_nll) / first_y.numel(),
                })
    per_document = torch.cat(losses).split([y.size(0) for _, _, y in panel])
    for (sha, _, y), losses in zip(panel, per_document):
        records.append({"sha256": sha, "bytes": y.numel(),
                        "nll_sum": losses.sum(dtype=torch.float64).item()})
    grads = {}
    if "global" in toggles:
        for name in consumers:
            state[name].requires_grad_(True)
        probe = defaultdict(list)
        _, first_x, first_y = panel[0]
        grad_x, grad_y = first_x[:1], first_y[:1]
        # Attribute gradients at float32 to separate folding/roundoff effects.
        loss = nll_sum(reconstruct(grad_x, state, config, probe=probe), grad_y) / grad_y.numel()
        for name, outputs in probe.items():
            gradient, *parts = torch.autograd.grad(loss, (state[name], *outputs), retain_graph=True)
            expected = torch.stack(parts).sum(0)
            torch.testing.assert_close(gradient, expected, rtol=5e-5, atol=1e-8)
            grads[name] = {"norm": gradient.norm().item(),
                           "max_additivity_error": (gradient - expected).abs().max().item(),
                           "per_invocation_norm": [part.norm().item() for part in parts]}
    producer_docs = step.get("docs", [])
    error = None
    if frozen_run is None and producer_docs:
        error = max(abs(row["nll_sum"] / row["bytes"] - nll)
                    for row, nll in zip(records, producer_docs))
        if precision == producer_precision and error > args.nll_atol:
            raise ValueError(f"Independent cal mismatch: {error:g}")
    return {"config": config, "seed": packed["seed"], "step": packed["step"],
            "device": args.device, "precision": precision,
            "producer_precision": producer_precision, "batch_windows": batch_windows,
            "freeze_sha256": freeze_sha, "candidate": args.candidate,
            "unique_parameters": unique, "weight_sha256": weight_sha, "log_sha256": log_sha,
            "split_sha256": digest(args.corpus), "max_producer_nll_delta": error,
            "torch_version": torch.__version__, "code_sha256": digest(Path(__file__)),
            "docs": records, "disabled_first_document": dict(interventions),
            "specialization_state": specialization_state(record, state, route_hits or {}),
            "consumers": {key: sorted(indices) for key, indices in consumers.items()},
            "bank_gradients": grads}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--docs", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", choices=("producer", "fp32", "bf16"), default="producer")
    parser.add_argument("--score-only", action="store_true", help="Skip cal ablations and gradient diagnostics")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--candidate")
    parser.add_argument("--nll-atol", type=float, default=5e-4)
    args = parser.parse_args()
    if args.docs < 1:
        parser.error("--docs must be positive")
    torch.set_num_threads(2)
    print(json.dumps(audit(args), indent=2))


if __name__ == "__main__":
    main()
