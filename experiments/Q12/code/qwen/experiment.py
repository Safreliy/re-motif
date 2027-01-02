"""Q12 C operator runner. Admission uses synthetic tokens; fit uses pinned train/dev."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

from data import Window, fit_panels, panel_digest
from mount import Format, fit, mount, raw, sha_file

MODEL_FILES = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}
SEED = 41341
FIT_STEPS = 256
FIT_SECONDS = 60.0
LEARNING_RATES = {"address": 0.06, "vq_lora": 0.002, "bf16_lora": 0.002}
ORDER = {"positions": ("address", "vq_lora", "bf16_lora"),
         "time": ("bf16_lora", "vq_lora", "address")}


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def write_binary(path, data, ledger):
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    actual = path.stat().st_size
    if actual != len(data) or actual != ledger["total"]:
        raise RuntimeError("physical overlay size mismatch")
    return {"file": path.name, "sha256": sha_file(path), "bytes": actual, "sections": ledger}


def checkpoint_tensors(path, expected):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as archive:
        if set(archive.keys()) != set(expected):
            raise ValueError("Qwen checkpoint has the wrong tensor inventory")
        weights = {}
        for name, shape in expected.items():
            value = archive.get_tensor(name)
            if tuple(value.shape) != tuple(shape) or value.dtype != torch.bfloat16:
                raise ValueError(f"Qwen checkpoint tensor geometry or dtype mismatch: {name}")
            weights[name] = value
    a = weights["model.embed_tokens.weight"]
    b = weights["lm_head.weight"]
    if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        raise ValueError("Qwen checkpoint's duplicated embedding and head differ")
    return weights


def load_model(weights_path, config_path, tokenizer_path, device):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import transformers
    from tokenizers import Tokenizer
    import tokenizers
    import safetensors

    inputs = {"model.safetensors": weights_path, "config.json": config_path,
              "tokenizer.json": tokenizer_path}
    for name, path in inputs.items():
        if sha_file(path) != MODEL_FILES[name]:
            raise ValueError(f"Qwen3 pinned artifact mismatch: {name}")
    config = Qwen3Config.from_json_file(str(config_path))
    if (config.num_hidden_layers, config.hidden_size, config.intermediate_size) != (28, 1024, 3072):
        raise ValueError("unexpected Qwen configuration")
    if not config.tie_word_embeddings:
        raise ValueError("Qwen configuration has untied embeddings")
    config._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(config)
    expected = {name: item.shape for name, item in model.state_dict().items()}
    weights = checkpoint_tensors(weights_path, expected)
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    model.tie_weights()
    model = model.requires_grad_(False).to(device).eval()
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError("model did not restore the exact tied embedding")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise RuntimeError("model did not restore BF16 parameters")
    version = {"python": platform.python_version(), "torch": torch.__version__,
               "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
               "safetensors": safetensors.__version__, "cuda": torch.version.cuda}
    return model, Tokenizer.from_file(str(tokenizer_path)), version


def model_digest(model):
    digest = sha256()
    for name, value in model.named_parameters():
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(raw(value))
    return digest.hexdigest()


def example(window, device):
    return torch.tensor([window.tokens], dtype=torch.long, device=device)


def logits(model, tokens):
    return model(tokens[:, :-1], use_cache=False).logits


def nll(model, tokens, reduction):
    value = logits(model, tokens).float()
    return F.cross_entropy(value.reshape(-1, value.shape[-1]), tokens[:, 1:].flatten(),
                           reduction=reduction)


@torch.no_grad()
def score(model, panels, device):
    start = time.perf_counter()
    results = {}
    for name, panel in panels.items():
        groups = {}
        for window in panel:
            aggregate = groups.setdefault(window.group, {"sum_nll": 0.0, "targets": 0})
            if len(window.tokens) < 2:
                raise ValueError("empty target window")
            aggregate["sum_nll"] += nll(model, example(window, device), "sum").item()
            aggregate["targets"] += len(window.tokens) - 1
        total = sum(r["targets"] for r in groups.values())
        value = sum(r["sum_nll"] for r in groups.values())
        results[name] = {"targets": total, "sum_nll": value, "nll_per_token": value / total,
                         "groups": groups, "order_sha256": panel_digest(panel)}
    return results, time.perf_counter() - start


def optimizer_bytes(optimizer):
    return sum(t.numel() * t.element_size() for state in optimizer.state.values()
               for t in state.values() if torch.is_tensor(t))


def describe_cuda():
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "cuda_device": torch.cuda.get_device_name()}


def train(model, patches, fmt, kind, train_panel, device, horizon, limit):
    params = []
    for index, (patch, (_, rank)) in enumerate(zip(patches, fmt.records(kind), strict=True)):
        params.extend(patch.reset_training(kind, rank, SEED + index))
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATES[kind], weight_decay=0.0)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    digest = sha256()
    wall_start = utc()
    start = time.perf_counter()
    steps = 0
    targets = 0
    while True:
        window = train_panel[steps % len(train_panel)]
        optimizer.zero_grad(set_to_none=True)
        loss = nll(model, example(window, device), "mean")
        if not torch.isfinite(loss):
            raise ArithmeticError("non-finite Qwen training NLL")
        loss.backward()
        optimizer.step()
        digest.update(window.packed())
        steps += 1
        targets += len(window.tokens) - 1
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if (horizon == "positions" and steps >= limit) or (horizon == "time" and elapsed >= limit):
            break
    return {"steps": steps, "targets": targets, "order_sha256": digest.hexdigest(),
            "train_seconds": elapsed, "start_utc": wall_start, "end_utc": utc(),
            "last_train_nll": loss.item(), "optimizer_state_bytes": optimizer_bytes(optimizer),
            "trainable_bytes": sum(p.numel() * p.element_size() for p in params), **describe_cuda()}


@torch.no_grad()
def verify_off(model, patches, probe, expected):
    for patch in patches:
        patch.enabled = False
    try:
        if not torch.equal(logits(model, probe), expected):
            raise RuntimeError("disabled overlay did not restore BF16 logits exactly")
    finally:
        for patch in patches:
            patch.enabled = True


@torch.no_grad()
def verify_base_off(model, patches, probe, expected, kind):
    if kind == "bf16_lora":
        verify_off(model, patches, probe, expected)
        return
    modes = [patch.mode for patch in patches]
    try:
        for patch in patches:
            patch.mode = "vq"
        if not torch.equal(logits(model, probe), expected):
            raise RuntimeError("VQ base differs after disabling the patch")
    finally:
        for patch, mode in zip(patches, modes, strict=True):
            patch.mode = mode


def run(args):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("operator CUDA BF16 admission failed")
    if args.mode == "fit" and args.domain is None:
        raise ValueError("fit requires the approved domain directory")
    if args.mode == "admission" and args.domain is not None:
        raise ValueError("admission uses only synthetic inputs")
    started = time.perf_counter()
    wall_start = utc()
    device = torch.device("cuda")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    model, tokenizer, versions = load_model(args.weights, args.config, args.tokenizer, device)
    model_load_seconds = time.perf_counter() - started
    if args.mode == "admission":
        rng = torch.Generator().manual_seed(SEED)
        panel = [Window("synthetic", tuple(row)) for row in
                 torch.randint(32, 10000, (8, 129), generator=rng).tolist()]
        stream, dev = panel[:4], {"synthetic": panel[4:]}
    else:
        stream, dev = fit_panels(args.domain, tokenizer, SEED)
    stop_at = args.stop_at
    if stop_at is not None and time.time() >= stop_at:
        raise RuntimeError("operator deadline elapsed")
    args.output.mkdir()
    checkpoint = args.output / "result.json"
    fmt = Format()
    patches = mount(model, fmt)
    underlying = model_digest(model)
    probe = example(stream[0], device)
    with torch.no_grad():
        bf16_logits = logits(model, probe)
    result = {"status": "running", "mode": args.mode, "seed": SEED, "model": MODEL_FILES,
              "model_source_file_bytes": args.weights.stat().st_size,
              "versions": versions, "model_load_seconds": model_load_seconds, "started_at": wall_start,
              "base": {}, "arms": {}, "mounts": fmt.mounts, "ranks": fmt.ranks(),
              "resident_base_tensor_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
              "frozen_tensor_sha256": underlying, "train_windows": len(stream),
              "scope": "synthetic" if args.mode == "admission" else "q12-development-only"}
    write_json(checkpoint, result)
    result["base"]["bf16"], result["bf16_dev_seconds"] = score(model, dev, device)
    parent = MODEL_FILES["model.safetensors"]
    vq_start = time.perf_counter()
    vq = fmt.encode("vq", parent, (fit(p.native, SEED + i) for i, p in enumerate(patches)))
    path = args.output / "base-vq.bin"
    result["base"]["vq_file"] = write_binary(path, vq, fmt.ledger("vq"))
    vq_parent = result["base"]["vq_file"]["sha256"]
    vq_fields = fmt.decode("vq", parent, path.read_bytes())
    for patch, fields in zip(patches, vq_fields, strict=True):
        patch.load_base(fields)
        patch.mode = "vq"
    torch.cuda.synchronize()
    result["vq_fit_export_seconds"] = time.perf_counter() - vq_start
    result["base"]["vq"], result["vq_dev_seconds"] = score(model, dev, device)
    with torch.no_grad():
        vq_logits = logits(model, probe)
    verify_off(model, patches, probe, bf16_logits)
    result["initial_disable_exact"] = True
    write_json(checkpoint, result)
    for horizon, order in ORDER.items():
        if args.mode == "admission" and horizon != "positions":
            continue
        entries = result["arms"].setdefault(horizon, {})
        for kind in order:
            if stop_at is not None and time.time() >= stop_at:
                result["status"] = "paused"
                write_json(checkpoint, result)
                raise RuntimeError("operator deadline elapsed between arms")
            limit = (4 if args.mode == "admission" else FIT_STEPS) if horizon == "positions" else FIT_SECONDS
            arm_start = time.perf_counter()
            training = train(model, patches, fmt, kind, stream, device, horizon, limit)
            export_start = time.perf_counter()
            patch_parent = parent if kind == "bf16_lora" else vq_parent
            patch_path = args.output / f"{horizon}-{kind}.bin"
            payload = fmt.encode(kind, patch_parent, (patch.export() for patch in patches))
            receipt = write_binary(patch_path, payload, fmt.ledger(kind))
            with torch.no_grad():
                before = [patch.overlay() for patch in patches]
                pre_logits = logits(model, probe)
                fields = fmt.decode(kind, patch_parent, patch_path.read_bytes())
                for patch, (_, rank), section, old in zip(patches, fmt.records(kind), fields, before, strict=True):
                    patch.deploy(kind, section, rank)
                    if not torch.equal(old, patch.overlay()):
                        raise RuntimeError("reconstruction differs from trained weight rows")
                if not torch.equal(pre_logits, logits(model, probe)):
                    raise RuntimeError("reconstruction differs from trained hard logits")
                verify_base_off(model, patches, probe, bf16_logits if kind == "bf16_lora" else vq_logits, kind)
            torch.cuda.synchronize()
            export_seconds = time.perf_counter() - export_start
            metrics, dev_seconds = score(model, dev, device)
            record = {"training": training, "file": receipt, "dev": metrics,
                      "export_and_reload_seconds": export_seconds, "dev_seconds": dev_seconds,
                      "arm_paid_seconds": time.perf_counter() - arm_start,
                      "roundtrip_exact": True, "disable_exact": True}
            if kind == "address":
                from mount import unpack_ids
                record["changed_address_tiles"] = sum(
                    (unpack_ids(field[0]) != patch.ids.cpu()).sum().item()
                    for patch, field in zip(patches, fields, strict=True))
            entries[kind] = record
            write_json(checkpoint, result)
        if horizon == "positions":
            trials = [entry["training"] for entry in entries.values()]
            if len({(x["targets"], x["order_sha256"]) for x in trials}) != 1:
                raise RuntimeError("position-matched exposure differs")
        else:
            times = [entry["training"]["train_seconds"] for entry in entries.values()]
            result["time_match"] = {"optimization_relative_spread": (max(times) - min(times)) / min(times),
                                    "tolerance": 0.05,
                                    "within_tolerance": max(times) <= 1.05 * min(times)}
    if model_digest(model) != underlying or sha_file(path) != vq_parent:
        raise RuntimeError("frozen tensors or VQ file changed")
    verify_off(model, patches, probe, bf16_logits)
    result.update({"frozen_tensors_exact": True, "frozen_vq_exact": True, "status": "complete",
                   "seconds": time.perf_counter() - started, "ended_at": utc()})
    write_json(checkpoint, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("admission", "fit"))
    for name in ("weights", "config", "tokenizer"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--domain", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-at", type=float, help="operator deadline as UTC epoch seconds")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
