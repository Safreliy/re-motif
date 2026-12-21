"""Numerical precondition for changing only the resident J30 unpack function."""

import torch

from mosaic22.b_unpack.unpack import BITS, byte_equal, encode_codes, frozen_modules, install


def codes_fixture(bits, device):
    codes = (torch.arange(128)[None, :] + torch.arange(16)[:, None] * 11) % (1 << bits)
    packed = torch.tensor(encode_codes(codes, bits), dtype=torch.uint8, device=device)
    values = (0.0, -0.0, .5, -.25, 1.0078125, -1.0078125, 1.015625, -1.015625,
              2.0 ** -130, -(2.0 ** -130), 2.0 ** -126, -(2.0 ** -126),
              2.0 ** -133, -(2.0 ** -133), 2.0 ** 12, -(2.0 ** 12))
    scales = torch.tensor(values, dtype=torch.bfloat16, device=device).unsqueeze(-1)
    return codes, packed, scales


def routed_dp(layer):
    experts = layer.mlp.experts
    return experts.dp if hasattr(experts, "dp") else experts


@torch.inference_mode()
def probe(target, kernel, lock):
    _, packed_dp = frozen_modules(lock)
    device = target.device
    fixture = []
    for bits in BITS:
        _, data, scales = codes_fixture(bits, device)
        expected = packed_dp.unpack(data, scales, bits)
        fixture.append({"bits": bits, "byte_equal": byte_equal(expected, kernel(data, scales, bits)),
                        "codes": 1 << bits, "blocks": len(scales)})
    if not all(row["byte_equal"] for row in fixture):
        return {"fixtures": fixture, "passed": False, "reason": "exhaustive_codes_mismatch"}
    dps = [routed_dp(layer) for layer in target.model.layers]
    selected = {(i, group.bits) for i in (0, len(dps) // 2, len(dps) - 1) for group in dps[i].groups}
    for bits in BITS:
        for i, dp in enumerate(dps):
            if any(group.bits == bits for group in dp.groups):
                selected.add((i, bits))
                break
    real = []
    for i, bits in sorted(selected):
        group = next(group for group in dps[i].groups if group.bits == bits)
        for key in ("g", "d"):
            data = getattr(group, key)[:1]
            scale = getattr(group, key + "s")[:1]
            expected = packed_dp.unpack(data, scale, bits)
            result = kernel(data, scale, bits)
            if not byte_equal(expected, result):
                return {"fixtures": fixture, "real": real, "passed": False,
                        "reason": "resident_matrix_mismatch", "failed_layer": i, "failed_bits": bits, "failed_kind": key}
            cost = {}
            for arm, fn in (("torch", packed_dp.unpack), ("cuda", kernel)):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(12):
                    fn(data, scale, bits)
                end.record()
                end.synchronize()
                cost[arm] = start.elapsed_time(end) / 12
            real.append({"layer": i, "bits": bits, "kind": key, "shape": list(expected.shape), "cuda_ms": cost})
    observed_bits = {row["bits"] for row in real}
    if observed_bits != set(BITS):
        return {"fixtures": fixture, "real": real, "passed": False, "reason": "missing_resident_precision"}

    # Use the first resident DP layer with at least eight physically skipped experts.
    route_probe = None
    for i, dp in enumerate(dps):
        active = sorted({slot for group in dp.groups for slot in group.ids.tolist()})
        skipped = sorted(set(range(dp.count)) - set(active))
        if len(skipped) >= 8 and len(active) >= 8:
            route_probe = i, dp, active, skipped
            break
    if route_probe is None:
        return {"fixtures": fixture, "real": real, "passed": False, "reason": "skipped_expert_control_unavailable"}
    i, dp, active, skipped = route_probe
    hidden = dp.groups[0].g.shape[-2] * 128
    controls = []
    for length in (1, 4):
        x = torch.linspace(-1, 1, hidden, device=device, dtype=torch.bfloat16).repeat(length, 1)
        probability = torch.full((length, 8), .125, device=device, dtype=torch.bfloat16)
        for mode, ids in (
            ("all_skipped", skipped[:8]), ("mixed", [value for pair in zip(active[:4], skipped[:4]) for value in pair])
        ):
            routes = torch.tensor(ids, device=device, dtype=torch.long).repeat(length, 1)
            expected = dp(x, routes, probability)
            calls = 0

            def traced(*args):
                nonlocal calls
                calls += 1
                return kernel(*args)

            with install(traced, lock):
                observed = dp(x, routes, probability)
            controls.append({"layer": i, "length": length, "case": mode, "calls": calls,
                             "byte_equal": byte_equal(expected, observed),
                             "correct_unpack_count": calls == 0 if mode == "all_skipped" else calls > 0})
    return {"fixtures": fixture, "real": real, "route_controls": controls,
            "passed": all(row["byte_equal"] and row["correct_unpack_count"] for row in controls)}
