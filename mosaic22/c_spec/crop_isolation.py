"""Measure native crop against the recorded retained state of the same block."""
from collections import Counter
import hashlib
from time import perf_counter

import torch

from mosaic22.model.runtime import token_sha


MASKED = "qsa_masked_pools"
REQUIRED = {"keys", "values", "qsa_complete_pools", "qsa_raw_tail", "ple_tokens",
            "ple_conv", "conv", "recurrent", "linear_length", "layer_length"}


def cpu(tensor):
    return tensor.to(device="cpu", copy=True, memory_format=torch.contiguous_format)


def raw_tail(history, size, start, kept, rejected):
    if len(history) != 1:
        raise ValueError("Expected one raw QSA record from one block")
    ratio, counts, groups = history[0]
    length = kept + rejected
    if (ratio != size or groups.ndim != 4 or groups.shape[0] != 1 or groups.shape[2] != size
            or counts.tolist() != [list(range(start, start + length + 1))]):
        raise ValueError("Unexpected QSA recording geometry")
    group, valid = divmod(start + kept, size)
    group -= start // size
    if not 0 <= group < groups.shape[1]:
        raise ValueError("QSA retained raw group was not recorded")
    expected = cpu(groups[:, group])
    expected[:, valid:] = 0
    return expected


def capture(state, qsa, prefix, kept, rejected=0):
    """Clone disjoint semantic fields before crop, or read the live state as it stands."""
    length = prefix + kept
    if int(state.get_seq_length()) != length + rejected:
        raise ValueError("Unexpected total cache length")
    entries = {}
    for li, layer in enumerate(state.layers):
        def put(label, value, slot=0):
            if not torch.is_tensor(value):
                value = torch.tensor(value, dtype=torch.int64)
            entries[label, li, slot] = cpu(value) if value.device.type != "cpu" else value.clone().contiguous()

        recorded_length = int(layer.get_seq_length())
        if recorded_length != length + rejected:
            raise ValueError(f"Unexpected position count at layer {li}: {recorded_length}")
        put("layer_length", recorded_length - rejected)
        for label in ("keys", "values"):
            rows = getattr(layer, label, None)
            if rows is not None and rows.numel():
                if rejected:
                    retained_count = rows.shape[-2] - rejected
                    capacity = getattr(layer, "sliding_window", length + 1) - 1
                    keep = min(retained_count, capacity)
                    rows = rows[..., retained_count - keep:retained_count, :]
                put(label, rows)
        for name, pool in getattr(layer, "compressed_states", {}).items():
            size = qsa[li]
            if name != "indexer" or pool.ndim != 3 or pool.shape[1] < length // size:
                raise ValueError("Unexpected QSA pool schema")
            visible = length // size
            put("qsa_complete_pools", pool[:, :visible], name)
            expected_capacity = visible + (length % size != 0)
            provisional = pool[:, visible:expected_capacity] if rejected else pool[:, visible:]
            put(MASKED, provisional, name)
            tail = (raw_tail(layer.compression_history[name], size, prefix, kept, rejected)
                    if rejected else layer.compression_tails[name])
            put("qsa_raw_tail", tail, name)
        if hasattr(layer, "cumulative_length_linear"):
            put("linear_length", int(layer.cumulative_length_linear) - rejected)
        for index, value in getattr(layer, "conv_states", {}).items():
            if not layer.is_conv_states_initialized[index]:
                continue
            if rejected:
                width = layer.conv_kernel_size[index]
                boundary = value.shape[-1] - rejected
                if boundary < width:
                    raise ValueError("Recorded convolution window is incomplete")
                value = value[..., boundary - width:boundary]
            label = {1: "ple_conv", 2: "ple_tokens"}.get(index, "conv")
            put(label, value, index)
        for index, value in getattr(layer, "recurrent_states", {}).items():
            if layer.is_recurrent_states_initialized[index]:
                if rejected:
                    states = layer.recurrent_states_history[index]
                    if len(states) != kept + rejected:
                        raise ValueError("Recurrent trajectory does not map to token positions")
                    value = states[kept]
                put("recurrent", value, index)
    sizes = Counter(label for label, _, _ in entries)
    if not REQUIRED.issubset(sizes) or sizes["ple_tokens"] != 1 or sizes["ple_conv"] != 1:
        raise ValueError(f"Incomplete cache coverage: {dict(sizes)}")
    if len(state.layers) != 40 or sizes["qsa_complete_pools"] != len(qsa):
        raise ValueError("Unexpected cache layer or QSA coverage")
    return entries


def sha_tensor(tensor):
    data = tensor.reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def compare(expected, observed):
    counters = {}
    for address in sorted(expected.keys() | observed.keys()):
        label, layer, slot = address
        row = counters.setdefault(label, {"fields": 0, "exact": 0, "schema_mismatch": 0,
                                          "max_abs_delta": 0.0, "nonfinite": 0, "first_difference": None})
        row["fields"] += 1
        a, b = expected.get(address), observed.get(address)
        mismatched_schema = a is None or b is None or a.shape != b.shape or a.dtype != b.dtype
        if not mismatched_schema and torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)):
            row["exact"] += 1
            continue
        if row["first_difference"] is None:
            row["first_difference"] = {
                "layer": layer, "slot": slot,
                "expected_sha256": sha_tensor(a) if a is not None else None,
                "observed_sha256": sha_tensor(b) if b is not None else None,
                "expected_shape": list(a.shape) if a is not None else None,
                "observed_shape": list(b.shape) if b is not None else None,
            }
        if mismatched_schema:
            row["schema_mismatch"] += 1
        elif a.numel():
            delta = (a.float() - b.float()).abs()
            finite = torch.isfinite(delta)
            row["nonfinite"] += delta.numel() - int(finite.sum())
            row["max_abs_delta"] = max(row["max_abs_delta"], float(delta.masked_fill(~finite, 0).max()))
    return {"by_field": counters, "visible_exact": all(row["exact"] == row["fields"]
            for name, row in counters.items() if name != MASKED)}


def fingerprints(snapshot):
    return {address: (str(tensor.dtype), tuple(tensor.shape), sha_tensor(tensor))
            for address, tensor in snapshot.items()}


def compare_fingerprints(reference, candidate):
    observed = fingerprints(candidate)
    mismatches = [
        {"field": key[0], "layer": key[1], "slot": key[2],
         "reference": reference.get(key), "observed": observed.get(key)}
        for key in sorted(reference.keys() | observed.keys()) if reference.get(key) != observed.get(key)
    ]
    return {"field_count": len(reference.keys() | observed.keys()), "mismatches": mismatches,
            "visible_exact": all(row["field"] == MASKED for row in mismatches)}


def snapshot_bytes(snapshot):
    return sum(tensor.nbytes for tensor in snapshot.values())


def qsa_ratios(target):
    return {i: int(indexer.compress_ratio) for i, layer in enumerate(target.model.layers)
            if (indexer := getattr(getattr(layer, "self_attn", None), "indexer", None)) is not None}


def logit_comparison(reference, observed):
    delta = (reference.float() - observed.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite target logits")
    return {"reference_id": int(reference.argmax()), "observed_id": int(observed.argmax()),
            "max_abs_delta": float(delta.max()), "bytes_equal": sha_tensor(reference) == sha_tensor(observed)}


@torch.inference_mode()
def diagnose(target, prompt, spec, progress):
    frozen = spec["input"]["frozen_greedy_ids"]
    prefix = len(prompt)
    qsa = qsa_ratios(target)
    envelope = spec["resource_envelope"]
    deadline = perf_counter() + envelope["worker_soft_s"]
    max_snapshot = envelope["expected_snapshot_max_bytes"]
    peak = forwards = 0
    results = []

    def step(frame, ids):
        nonlocal forwards
        if perf_counter() >= deadline or forwards == envelope["max_forwards"]:
            raise TimeoutError("D02 crop diagnostic limit reached")
        forwards += 1
        output = target.prefill(ids) if frame is None else target.forward(ids, frame.state)
        if perf_counter() >= deadline:
            raise TimeoutError("D02 crop diagnostic forward exceeded the bound")
        return output

    def snapshot(frame, index, retained_cpu, reject=0):
        nonlocal peak
        current = capture(frame.state, qsa, prefix, index, reject)
        peak = max(peak, retained_cpu + snapshot_bytes(current))
        if peak > max_snapshot:
            raise MemoryError("D02 crop diagnostic exceeded CPU snapshot bound")
        return current

    for kept in spec["arms"]["retained"]:
        teacher_inputs = frozen[kept:kept + 3]
        progress["phase"] = f"retained_{kept}_baseline"
        frame = step(None, prompt)
        prefill_id = target.ids(frame.logits)[-1]
        clean, logits = [], []
        for tok in frozen[:kept]:
            frame = step(frame, [tok])
        retained_cpu = 0
        for position in range(4):
            if position:
                frame = step(frame, [teacher_inputs[position - 1]])
            current = snapshot(frame, kept + position, retained_cpu)
            clean.append(current)
            logits.append(cpu(frame.logits[-1]))
            retained_cpu += snapshot_bytes(current)
        del frame, current
        b1_ids = [prefill_id, *(int(x.argmax()) for x in logits)]
        baseline_exact = b1_ids == [frozen[0], *frozen[kept:kept + 4]]

        alternatives, suffix_a, logits_a = [], [], []
        for arm, offsets in zip(("a", "b"), spec["arms"]["offsets"], strict=True):
            progress["phase"] = f"retained_{kept}_suffix_{arm}"
            frame = step(None, prompt)
            start_id = target.ids(frame.logits)[-1]
            vocab = frame.logits.size(-1)
            suffix = [(frozen[kept] + offset) % vocab for offset in offsets]
            if any(tok in spec["input"]["eos_ids"] or tok == frozen[kept] for tok in suffix):
                raise ValueError("Invalid predetermined suffix")
            proposal = frozen[:kept] + suffix
            frame.state.activate_past_recording(recurrent_states_to_keep=len(proposal) - 1)
            frame = step(frame, proposal)
            retained_predictions = target.ids(frame.logits)[:kept]
            expected = snapshot(frame, kept, retained_cpu, len(suffix))
            before_size = snapshot_bytes(expected)
            same_block_vs_b1 = compare(clean[0], expected)
            observed_logits = cpu(frame.logits[kept - 1])
            frame.state.crop(-len(suffix))
            actual = snapshot(frame, kept, retained_cpu + before_size)
            isolated = compare(expected, actual)
            del expected
            report = {"suffix": suffix, "retained_prediction_ids": retained_predictions,
                      "prefill_id": start_id,
                      "forced_reject_by_block": retained_predictions[-1] != suffix[0],
                      "same_block_crop": isolated, "same_block_before_crop_vs_b1": same_block_vs_b1,
                      "steps": []}
            for position in range(4):
                if position:
                    frame.state.activate_past_recording(recurrent_states_to_keep=0)
                    frame = step(frame, [teacher_inputs[position - 1]])
                    frame.state.crop(0)
                    actual = snapshot(frame, kept + position, retained_cpu)
                    observed_logits = cpu(frame.logits[-1])
                row = {"teacher_input_id": teacher_inputs[position - 1] if position else None,
                       "versus_b1": compare(clean[position], actual),
                       "logits_versus_b1": logit_comparison(logits[position], observed_logits)}
                if arm == "a":
                    suffix_a.append(fingerprints(actual))
                    logits_a.append(observed_logits)
                else:
                    row["versus_suffix_a"] = compare_fingerprints(suffix_a[position], actual)
                    row["logits_versus_suffix_a"] = logit_comparison(logits_a[position], observed_logits)
                report["steps"].append(row)
                del actual
            del frame
            alternatives.append(report)
        second = alternatives[1]
        suffix_exact = (alternatives[0]["retained_prediction_ids"] == second["retained_prediction_ids"]
                        and all(step_row["versus_suffix_a"]["visible_exact"]
                                and step_row["logits_versus_suffix_a"]["reference_id"]
                                == step_row["logits_versus_suffix_a"]["observed_id"]
                                for step_row in second["steps"]))
        results.append({"retained": kept, "b1_output_ids": b1_ids, "b1_matches_frozen": baseline_exact,
                        "same_block_crop_pass": all(row["same_block_crop"]["visible_exact"] for row in alternatives),
                        "suffix_invariance_pass": suffix_exact, "arms": alternatives})
        progress["completed_scenarios"] = results.copy()
    if perf_counter() >= deadline:
        raise TimeoutError("D02 crop diagnostic state comparison exceeded the bound")
    actual_ids = [case["prefill_id"] for scenario in results for case in scenario["arms"]]
    actual_ids.extend(row["logits_versus_b1"]["observed_id"] for scenario in results
                      for case in scenario["arms"] for row in case["steps"])
    return {"scenarios": results, "forwards": forwards, "cpu_snapshot_peak_bytes": peak,
            "qsa_group_sizes": qsa, "diagnostic_ids": actual_ids,
            "output_token_sha256": token_sha(actual_ids),
            "crop_isolation_pass": all(row["same_block_crop_pass"] and row["suffix_invariance_pass"]
                                       and row["b1_matches_frozen"]
                                       and all(arm["forced_reject_by_block"] for arm in row["arms"])
                                       for row in results)}
