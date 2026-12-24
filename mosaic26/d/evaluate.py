"""Evaluate sealed Olala patches layer by layer, omitting replaced BF16 weights."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from .codec import Runtime
from .weights import HEADER_SHA, MODEL_BYTES, Ranges, sha

EXPERT_KEYS = ("mlp.experts.experts.weight", "mlp.experts.output_experts.weight")
REVISION = "8528ab5107fb64fd5f8e74d57cfa9d8dfa81d1d7"
METRIC = "nll_target_tokens_v1"


class Routed(nn.Module):
    def __init__(self, total, native_experts, up, down, patched=None, tiled=True):
        super().__init__()
        self.total = total
        self.native = {expert: row for row, expert in enumerate(native_experts)}
        self.up = up
        self.down = down
        self.patched = patched
        self.tiled = tiled
        self.route_counts = [0] * total
        self.slots = 0

    def forward(self, x, gate, experts):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        ids = experts.reshape(-1)
        order = ids.argsort(stable=True)
        token = order // experts.shape[-1]
        scales = gate.reshape(-1)[order].float()
        counts = ids.bincount(minlength=self.total).tolist()
        active_counts = ids[gate.reshape(-1).ne(0)].bincount(minlength=self.total).tolist()
        self.slots += ids.numel()
        output = x.new_zeros(x.shape, dtype=torch.float32)
        start = 0
        for expert, count in enumerate(counts):
            if count == 0:
                continue
            end = start + count
            rows = token[start:end]
            sample = x[rows]
            index = self.native.get(expert)
            if index is None:
                values = self.patched(sample, expert, self.tiled).to(x.dtype)
            else:
                h = F.linear(sample, self.up[index].to(x.dtype)).relu().square()
                values = F.linear(h, self.down[index].to(x.dtype))
            output.index_add_(0, rows, values.float() * scales[start:end, None])
            self.route_counts[expert] += active_counts[expert]
            start = end
        return output.to(x.dtype).reshape(shape)


def source_config(model):
    # The archived loader enforces all source and configuration SHAs.
    from mosaic23.data.collect_olala import load_source
    source = load_source(model)
    config = source.OlalaConfig.from_pretrained(model, local_files_only=True)
    if (config.dtype != torch.bfloat16 or config.use_value_embedding or config.normalize_embeddings
            or not config.normalize_embeddings_ngpt or config.final_norm or config.patch_level_training
            or config.normalize_lm_head or config.logits_scaling_ngpt):
        raise ValueError("Unexpected Olala model configuration")
    return source, config


def make_block(source, config, weights, layer, device, spec, root, tiled):
    layer_type = config.layers_config[layer]
    mlp_type = config.layers_mlp_config[layer] if config.layers_mlp_config else "m"
    with torch.device("meta"):
        block = source.OlalaMonoBlock(config, layer, layer_type, mlp_type=mlp_type)
    prefix = f"model.layers.{layer}."
    patched = None
    ids = []
    packed_bytes = 0
    file_bytes = 0
    if spec:
        path = root / spec["artifact"]
        ids = spec["expert_ids"]
        file_bytes = path.stat().st_size
        if spec["kind"] == "rvq":
            runtime = Runtime(path, device, layer=layer)
            if runtime.layer != layer or runtime.experts != ids:
                raise ValueError("Recipe does not match the saved expert IDs")
            patched = runtime.forward
            packed_bytes = runtime.bytes
        elif spec["kind"] == "surrogate":
            module, cls = spec["factory"].split(":")
            overlay = getattr(importlib.import_module(module), cls)(path).to(device).eval()
            if overlay.layer != layer or overlay.ids != ids:
                raise ValueError("Surrogate does not match the saved expert IDs")
            packed_bytes = sum(t.nbytes for t in overlay.state_dict().values())

            def patched(x, expert, _tiled):
                return overlay(x.float(), expert)
        else:
            raise ValueError(f"Unknown patch kind {spec['kind']}")
    native_experts = [e for e in range(config.moe_num_routed_experts) if e not in ids]
    if spec and len(native_experts) + len(ids) != config.moe_num_routed_experts:
        raise ValueError("Invalid patched expert list")
    native = []
    removed = 0
    for key in EXPERT_KEYS:
        shape = weights.header[prefix + key]["shape"]
        removed += len(ids) * 2 * math.prod(shape[1:])
        if not native_experts:
            native.append(None)
        else:
            weight = weights.get(prefix + key)
            if len(native_experts) != shape[0]:
                weight = weight[native_experts]
            native.append(weight.to(device))
    routed = Routed(config.moe_num_routed_experts, native_experts, *native, patched, tiled=tiled)
    original_params = sum(value.nbytes for value in native if value is not None)
    if spec:
        block.mlp.experts = routed
    parameters = {}
    for key in weights.header:
        if not key.startswith(prefix):
            continue
        name = key.removeprefix(prefix)
        if name in EXPERT_KEYS:
            if not spec:
                parameters[name] = native[EXPERT_KEYS.index(name)]
        else:
            parameters[name] = weights.get(key).to(device)
    block.load_state_dict(parameters, assign=True, strict=True)
    if not spec:
        # Keep the original module for the baseline, and independently observe routes.
        def observe(_module, inputs):
            _, gate, experts = inputs
            active = experts.flatten()[gate.flatten().ne(0)]
            counts = active.bincount(minlength=routed.total).tolist()
            routed.slots += experts.numel()
            routed.route_counts = [n + m for n, m in zip(routed.route_counts, counts, strict=True)]
        block.mlp.experts.register_forward_pre_hook(observe)
    block.mlp.tokens_per_expert = torch.zeros(config.moe_num_routed_experts, device=device)
    if layer_type == "V":
        for name, module in list(block.mixer.named_children()):
            if isinstance(module, source.OlalaRotaryEmbedding):
                with torch.device(device):
                    restored = source.OlalaRotaryEmbedding(config, block.mixer.head_dim, config.rope_theta)
                setattr(block.mixer, name, restored)
    return block.eval(), routed, dict(native_expert_tensor_bytes=original_params, packed_bytes=packed_bytes,
                                      removed_bf16_bytes=removed, patch_file_bytes=file_bytes)


def validate(args):
    plan = json.loads(args.plan.read_bytes())
    documents_sha = sha(args.documents)
    if (plan["revision"] != REVISION or plan["metric"] != METRIC
            or plan["documents_sha256"] != documents_sha or plan["arms"].get("native") != []):
        raise ValueError("Invalid plan or document SHA")
    arms = plan["arms"]
    for specs in arms.values():
        layers = [spec["layer"] for spec in specs]
        if len(set(layers)) != len(layers) or any(layer not in range(36) for layer in layers):
            raise ValueError("Invalid patch layer")
        for spec in specs:
            path = args.plan.parent / spec["artifact"]
            if sha(path) != spec["sha256"]:
                raise ValueError(f"Patch SHA mismatch: {path}")
    if plan["split"] == "test":
        if args.freeze is None:
            raise ValueError("Independent freeze required for test")
        freeze = json.loads(args.freeze.read_bytes())
        if (freeze["plan_sha256"] != sha(args.plan) or freeze["documents_sha256"] != documents_sha
                or freeze["metric"] != METRIC or freeze["header_sha256"] != HEADER_SHA):
            raise ValueError("Freeze differs from evaluation input")
        for filename, digest in freeze["code_sha256"].items():
            if sha(Path(filename)) != digest:
                raise ValueError(f"Freeze differs on code {filename}")
    windows = json.loads(args.documents.read_bytes())["windows"]
    if not windows or len({w["window_id"] for w in windows}) != len(windows):
        raise ValueError("Empty or repeated windows")
    if any(not 1 <= w.get("score_from", 1) < len(w["tokens"]) for w in windows):
        raise ValueError("Invalid scoring window")
    return plan, windows


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak(device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


@torch.inference_mode()
def run(args):
    plan, windows = validate(args)
    specs = {spec["layer"]: spec for spec in plan["arms"][args.arm]}
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    os.environ["HF_MODULES_CACHE"] = str(Path(".hf-modules").resolve())
    source, config = source_config(args.model)
    weights = Ranges(args.ranges)
    started = time.monotonic()
    with args.output.open("x", encoding="utf-8") as file:
        def emit(**row):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=file, flush=True)

        emit(arm=args.arm, split=plan["split"], metric=METRIC, torch=torch.__version__,
             device=str(device), plan_sha256=sha(args.plan), header_sha256=HEADER_SHA,
             documents_sha256=sha(args.documents), tiled=args.tiled)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        tokens = [torch.tensor(w["tokens"], dtype=torch.long) for w in windows]
        embedding = weights.get("model.embedding.weight")
        states = [F.normalize(F.embedding(seq, embedding).to(device), dim=-1)[None] for seq in tokens]
        del embedding
        embedding_peak = peak(device)
        removed = 0
        files = {}
        for layer in range(config.num_hidden_layers):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            loaded = time.monotonic()
            spec = specs.get(layer)
            block, routed, ledger = make_block(source, config, weights, layer, device, spec,
                                               args.plan.parent, args.tiled)
            sync(device)
            load_seconds = time.monotonic() - loaded
            load_peak = peak(device)
            base = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            forward = time.monotonic()
            document_routes = {}
            for i, state in enumerate(states):
                position = torch.arange(state.shape[1], device=device)
                cu, max_len = source._packed_doc_cu_seqlens(position[None], device)
                before = routed.route_counts.copy() if spec else None
                states[i] = block(state, position_ids=position[None], cache_position=position,
                                  cache_params=None, cu_seqlens=cu, max_seqlen=max_len)
                if spec:
                    doc = document_routes.setdefault(windows[i]["doc_id"], {})
                    for expert, count in enumerate(routed.route_counts):
                        delta = count - before[expert]
                        if delta:
                            doc[expert] = doc.get(expert, 0) + delta
            sync(device)
            patched_ids = spec["expert_ids"] if spec else []
            removed += ledger["removed_bf16_bytes"]
            if spec:
                files[spec["sha256"]] = ledger["patch_file_bytes"]
            emit(layer=layer, load_seconds=load_seconds, forward_seconds=time.monotonic()-forward,
                 baseline_allocated_bytes=base, peak_allocated_bytes=peak(device),
                 load_peak_allocated_bytes=load_peak,
                 slots=routed.slots, route_counts=routed.route_counts,
                 patched_slots=sum(routed.route_counts[e] for e in patched_ids),
                 routes_by_document=document_routes, **ledger)
            del block, routed
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        head = weights.get("lm_head.weight").to(device)
        docs = {}
        for i, (window, seq) in enumerate(zip(windows, tokens, strict=True)):
            first = window.get("score_from", 1)
            doc = docs.setdefault(window["doc_id"], dict(nll_sum=0.0, tokens=0))
            targets = seq[first:].to(device)
            for offset, chunk in enumerate(targets.split(16)):
                start = first - 1 + 16 * offset
                logits = F.linear(states[i][0, start:start+len(chunk)], head).float()
                true = logits.gather(-1, chunk[:, None]).squeeze(-1)
                doc["nll_sum"] += float((torch.logsumexp(logits, dim=-1) - true).sum(dtype=torch.float64))
                doc["tokens"] += len(chunk)
        for doc, row in docs.items():
            emit(doc_id=doc, arm=args.arm, **row)
        total_nll = sum(row["nll_sum"] for row in docs.values())
        total_tokens = sum(row["tokens"] for row in docs.values())
        emit(status="complete", elapsed_seconds=time.monotonic()-started,
             arm=args.arm, nll_sum=total_nll, tokens=total_tokens,
             ppl=math.exp(total_nll/total_tokens), final_peak_allocated_bytes=peak(device),
             embedding_peak_allocated_bytes=embedding_peak,
             replaced_native_bytes=removed, patch_file_bytes=sum(files.values()),
             modeled_file_bytes=MODEL_BYTES - removed + sum(files.values()),
             verified_ranges={path.name: digest for path, digest in weights.verified.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("documents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--tiled", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
