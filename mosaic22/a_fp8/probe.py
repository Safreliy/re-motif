"""One real FP8 source layer, shared across fixed teacher-forced inputs."""
import hashlib
from time import perf_counter

import torch


class LayerTiming:
    def __init__(self, budget_s):
        self.deadline = perf_counter() + budget_s
        self.read_s = self.transfer_s = self.dequant_s = 0.0
        self.cpu_bytes = self.transfer_bytes = 0
        self.phase = "preflight"

    def check(self, phase):
        self.phase = phase
        if perf_counter() >= self.deadline:
            raise TimeoutError(phase)

    def sync(self):
        torch.cuda.synchronize()

    def read(self, fn):
        name = "cpu_materialize"
        self.check(name)
        start = perf_counter()
        values = tuple(t.contiguous().clone() for t in fn())
        self.read_s += perf_counter() - start
        self.cpu_bytes += sum(t.nbytes for t in values)
        self.check(name)
        return values

    def transfer(self, values):
        name = "host_to_cuda"
        self.check(name)
        start = perf_counter()
        output = tuple(t.to("cuda") for t in values)
        self.sync()
        self.transfer_s += perf_counter() - start
        self.transfer_bytes += sum(t.nbytes for t in values)
        self.check(name)
        return output

    def decode_weights(self, values, destination, dequant):
        name = "fp8_decode"
        self.check(name)
        start = perf_counter()
        for i, out in enumerate(destination):
            raw, scale = values[2 * i:2 * i + 2]
            if raw.shape != out.shape:
                raise ValueError("Expert projection shape differs")
            out.copy_(dequant(raw, scale))
        self.sync()
        self.dequant_s += perf_counter() - start
        self.check(name)

    def summary(self):
        return {"host_materialize_s": self.read_s, "host_staged_bytes": self.cpu_bytes,
                "h2d_s": self.transfer_s, "h2d_bytes": self.transfer_bytes,
                "fp8_decode_and_place_s": self.dequant_s}


def load_l0(model_dir, ids, hf, timing, tile):
    from mosaic19.model19 import BASE, Store, dequant

    cfg = hf.Qwen4MoeTextConfig.from_pretrained(model_dir, local_files_only=True)
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    if (cfg.hidden_size != 2048 or cfg.num_experts != 256 or cfg.moe_intermediate_size != 512
            or cfg.layer_types[0] != "linear_attention" or 1 in cfg.ple_layer_ids):
        raise ValueError("Unexpected L0 topology")
    with torch.device("meta"):
        layer = hf.Qwen4MoeTextDecoderLayer(cfg, 0)
    rotary = hf.Qwen4MoeTextRotaryEmbedding(config=cfg).to("cuda")
    prefix = f"{BASE}layers.0."
    gu = torch.empty((256, 1024, 2048), device="cuda", dtype=torch.bfloat16)
    down = torch.empty((256, 2048, 512), device="cuda", dtype=torch.bfloat16)
    state = {"mlp.experts.gate_up_proj": gu, "mlp.experts.down_proj": down}
    keys = [name for name in layer.state_dict() if name not in state]
    with Store(model_dir) as store:
        # Only the row gather is touched. The file-backed embedding itself never
        # becomes a full device tensor or a second on-disk weight file.
        rows = timing.read(lambda: (store.get(BASE + "embed_tokens.weight")[ids.cpu()],))
        embedding, = timing.transfer(rows)
        dense = timing.read(lambda: (store.get(prefix + key) for key in keys))
        for key, value in zip(keys, timing.transfer(dense), strict=True):
            state[key] = value
        del dense, rows
        for start in range(0, 256, tile):
            entries = []
            target = []
            for expert in range(start, min(start + tile, 256)):
                for role, output in (
                    ("gate", gu[expert, :512]), ("up", gu[expert, 512:]), ("down", down[expert])
                ):
                    key = f"{prefix}mlp.experts.{expert}.{role}_proj.weight"
                    entries.extend((key, key + "_scale_inv"))
                    target.append(output)
            raw = timing.read(lambda: (store.get(key) for key in entries))
            gpu = timing.transfer(raw)
            timing.decode_weights(gpu, target, dequant)
            del raw, gpu
    layer.load_state_dict(state, strict=True, assign=True)
    layer.eval().requires_grad_(False)
    logical = sum(value.nbytes for value in state.values())
    timing.sync()
    return layer, rotary, embedding, cfg, logical


def step(layer, rotary, embedding, ids, hc_count):
    pos = torch.arange(ids.size(1), device=embedding.device)
    pos = pos[None, None, :].expand(3, ids.size(0), -1)
    return layer(embedding.repeat(1, 1, hc_count), position_embeddings=rotary(embedding, pos),
                 attention_mask=None, conv_mask=None, cache=None, ple_input_ids=ids)


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()


def compare(plain, grouped, limit, max_delta):
    details = []
    for reference, candidate in zip(plain, grouped, strict=True):
        a, b = reference.float(), candidate.float()
        finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        if not finite:
            details.append({"finite": False, "pass": False})
            continue
        error = (a - b).abs()
        rms = a.square().mean().sqrt().clamp_min(1e-12)
        nrms = float(error.square().mean().sqrt() / rms)
        peak = float(error.max())
        exact = int(torch.eq(reference, candidate).sum())
        details.append({"finite": True, "normalized_rms": nrms, "max_abs_delta": peak,
                        "max_abs_delta_over_reference_rms": float(error.max() / rms),
                        "exact_entries": exact, "entries": a.numel(),
                        "pass": nrms <= limit and float(error.max() / rms) <= max_delta})
    return details


def score_outputs(representation, protocol):
    rules = protocol["verification"]
    sources = [entry["id"] for entry in protocol["sources"]]
    if len(sources) != 4 or any(len(representation[arm]) != 2 for arm in ("b1", "b4")):
        raise ValueError("Both ABBA arms must contain two repetitions of four examples")
    hidden_digests = {
        arm: [{source: fingerprint(row) for source, row in zip(sources, tensor, strict=True)}
              for tensor in repetitions]
        for arm, repetitions in representation.items()
    }
    pairwise = [compare(a, b, rules["normalized_rms_limit"],
                        rules["per_input_max_delta_limit_in_reference_rms_units"])
                for a, b in zip(representation["b1"], representation["b4"], strict=True)]
    repeated = torch.equal(*representation["b1"])
    comparisons_passed = sum(row["pass"] for pair in pairwise for row in pair)
    return {"output_hidden_sha256": hidden_digests, "numerical_pairs": pairwise,
            "comparisons_passed": comparisons_passed, "comparisons_required": 8,
            "repeat_b1_exact": repeated, "numerical_pass": repeated and comparisons_passed == 8}


@torch.inference_mode()
def run(model_dir, raw_ids, hf, protocol, timing):
    gpu_before, total = torch.cuda.mem_get_info()
    floor = protocol["memory_budget"]["prelaunch_min_free_cuda_bytes"]
    if gpu_before < floor:
        raise MemoryError("A-FP8-01 resident GPU admission floor not met")
    torch.cuda.reset_peak_memory_stats()
    ids = torch.tensor(raw_ids, dtype=torch.long, device="cpu")
    begin = perf_counter()
    layer, rotary, embedding, cfg, bytes_layer = load_l0(
        model_dir, ids, hf, timing, protocol["memory_budget"]["read_transfer_expert_tile"]
    )
    load_s = perf_counter() - begin
    ids = ids.to("cuda")

    def forward(grouped):
        timing.check("teacher_forced_forward")
        if grouped:
            hidden = step(layer, rotary, embedding, ids, cfg.hc_count)
        else:
            hidden = torch.cat([
                step(layer, rotary, row[None], token_ids[None], cfg.hc_count)
                for row, token_ids in zip(embedding, ids, strict=True)
            ])
        timing.sync()
        timing.check("teacher_forced_forward")
        return hidden

    warm_start = perf_counter()
    forward(False)
    forward(True)
    warm_s = perf_counter() - warm_start
    timings, representation = {}, {}
    for branch in ("b1", "b4", "b4", "b1"):
        begin = perf_counter()
        output = forward(branch == "b4")
        timings.setdefault(branch, []).append(perf_counter() - begin)
        representation.setdefault(branch, []).append(output)
    timing.check("numerical_comparison")
    numerical = score_outputs(representation, protocol)
    timing.check("numerical_comparison")
    return {**timing.summary(), "single_load_s": load_s, "load_s_per_input": load_s / len(raw_ids),
            "warmup_s": warm_s, "trial_forward_s": timings,
            "single_load_plus_forward_s": {k: [load_s + t for t in values] for k, values in timings.items()},
            **numerical,
            "gpu_free_before_bytes": gpu_before, "gpu_total_bytes": total,
            "gpu_free_after_bytes": torch.cuda.mem_get_info()[0],
            "logical_layer_bytes": bytes_layer,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}
