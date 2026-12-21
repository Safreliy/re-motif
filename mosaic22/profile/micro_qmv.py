"""Bounded fused unpack+matvec trial on routed J30 tensors and activations."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mosaic22.model.runtime import bound, load, token_sha
from mosaic22.model.target import J30Target
from mosaic22.profile.nvrtc_qmv import FusedMatvec

import torch
from torch.nn import functional as F

MAX_RELATIVE_RMSE = 0.0025
MAX_PEAK_NORMALIZED_ERROR = 0.0078125


def benchmark(fn, repeats):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    before = time.perf_counter()
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    end.synchronize()
    return {"device_us": 1000 * start.elapsed_time(end) / repeats,
            "wall_us": 1e6 * (time.perf_counter() - before) / repeats}


def routed_state(model, target, prefix, layers):
    activation = {}
    hooks = []
    step_only = False
    for layer in layers:
        def save(_, args, key=layer):
            if step_only:
                activation[key] = (args[0][0].clone().contiguous(), args[1][0].tolist())
        hooks.append(model.layers[layer].mlp.experts.register_forward_pre_hook(save))
    try:
        state = target.prefill(prefix)
        next_id = target.ids(state.logits)
        step_only = True
        target.forward(next_id, state.state)
    finally:
        for hook in hooks:
            hook.remove()
    return activation


def matrix_trials(model, activation, fused, repeats):
    from mosaic19.controls.packed_dp import unpack

    rows = []
    for layer, (vector, route) in activation.items():
        experts = model.layers[layer].mlp.experts
        packed = getattr(experts, "dp", experts)
        for group in packed.groups:
            choices = [(idx, int(exp)) for idx, exp in enumerate(group.ids.tolist()) if exp in route]
            if not choices:
                continue
            index, expert = choices[0]
            gate_up = F.linear(vector, unpack(group.g[index], group.gs[index], group.bits))
            gate, up = gate_up.chunk(2)
            down_input = (F.silu(gate) * up).contiguous()
            matrices = (
                ("gate_up", group.g[index], group.gs[index], vector),
                ("down", group.d[index], group.ds[index], down_input),
            )
            for role, data, scale, input_vector in matrices:
                def control():
                    return F.linear(input_vector, unpack(data, scale, group.bits))

                def candidate():
                    return fused(data, scale, input_vector, group.bits)

                lhs, rhs = control(), candidate()
                if lhs.shape != rhs.shape or not torch.isfinite(rhs).all():
                    raise RuntimeError("Invalid fused shape or nonfinite result")
                residual = (lhs.float() - rhs.float()).abs()
                rms_error = residual.square().mean().sqrt().item()
                max_error = residual.max().item()
                rms_relative = rms_error / max(lhs.float().square().mean().sqrt().item(), 1e-12)
                peak_normalized = max_error / max(lhs.abs().max().item(), 1e-12)
                numerical_pass = (rms_relative <= MAX_RELATIVE_RMSE
                                  and peak_normalized <= MAX_PEAK_NORMALIZED_ERROR)
                order = ("control", "candidate", "candidate", "control")
                timed = []
                for slot, arm in enumerate(order):
                    stats = benchmark(control if arm == "control" else candidate, repeats)
                    timed.append({"arm": arm, "slot": slot, **stats})
                ratios = [timed[1]["device_us"] / timed[0]["device_us"],
                          timed[2]["device_us"] / timed[3]["device_us"]]
                rows.append({"layer": layer, "expert": expert, "bits": group.bits, "role": role,
                             "matrix_shape": [data.shape[0], input_vector.numel()],
                             "device_ratio_candidate_over_control": statistics.geometric_mean(ratios),
                             "rms_error": rms_error, "max_error": max_error,
                             "relative_rms_error": rms_relative, "peak_normalized_max_error": peak_normalized,
                             "numerical_pass": numerical_pass,
                             "fraction_exact_bf16": (lhs == rhs).float().mean().item(),
                             "pack_bytes": data.nbytes + scale.nbytes, "trials": timed})
    if not rows:
        raise RuntimeError("Open prefix did not activate an eligible packed expert")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "inputs", "binding", "fixture"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("binding-sha256", "fixture-sha256"):
        parser.add_argument("--" + name, required=True)
    opt = parser.parse_args()
    root = opt.root.resolve(strict=True)
    if not sys.flags.isolated or not sys.dont_write_bytecode or not all(
        path.resolve(strict=True).is_relative_to(root)
        for path in (opt.inputs, opt.binding, opt.fixture, Path.cwd())
    ):
        raise RuntimeError("B requires isolated XXII paths and -IB")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="strict")
    bound(opt.binding, opt.binding_sha256)
    doc = json.loads(bound(opt.fixture, opt.fixture_sha256).read_bytes())
    with redirect_stdout(sys.stderr):
        model, head, _, bench, *_ = load(
            opt.inputs, Path("E:/MosaicXX").resolve(), Path("E:/MosaicXIX").resolve(),
            "shared2001", lambda *args, **kwargs: None,
        )
        target = J30Target(model, head, bench)
        started = time.perf_counter()
        fused = FusedMatvec()
        compile_s = time.perf_counter() - started
    print(json.dumps({"event": "ready", "binding_sha256": opt.binding_sha256}), flush=True)
    try:
        for line in sys.stdin:
            case = json.loads(line)
            start = time.perf_counter()
            prefix = doc["ids"][:256]
            if case["input_sha256"] != token_sha(prefix):
                raise RuntimeError("B micro benchmark open input changed")
            with torch.inference_mode(), redirect_stdout(sys.stderr):
                active = routed_state(model, target, prefix, (0, 20, 39))
                rows = matrix_trials(model, active, fused, 25)
            passes = all(result["numerical_pass"] for result in rows)
            row = {
                "case_id": case["case_id"], "input_sha256": case["input_sha256"],
                "stop": "fixed" if passes else "numeric_mismatch",
                "tokens": len(prefix), "elapsed_s": time.perf_counter() - start,
                "input_token_binding": True, "numerical_pass": passes,
                "acceptance_thresholds": {"relative_rms_error": MAX_RELATIVE_RMSE,
                                          "peak_normalized_max_error": MAX_PEAK_NORMALIZED_ERROR},
                "compile_s": compile_s, "kernels": rows, "device": torch.cuda.get_device_name(),
                "capability": torch.cuda.get_device_capability(),
                "kernel_sha256": hashlib.sha256(Path(__file__).with_name("fused_qmv.cu").read_bytes()).hexdigest(),
            }
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    finally:
        fused.close()


if __name__ == "__main__":
    main()
