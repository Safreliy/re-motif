"""Diagnostic audit of actual cache tensors and greedy continuation after a forced crop."""
import torch

STATE_FIELDS = ("keys", "values", "compressed_states", "compression_tails",
                "conv_states", "recurrent_states", "cumulative_length_linear", "cumulative_length")


def tensors(value, prefix=()):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, dict):
        for key, entry in sorted(value.items()):
            yield from tensors(entry, (*prefix, key))
    elif isinstance(value, (tuple, list)):
        for i, entry in enumerate(value):
            yield from tensors(entry, (*prefix, i))


def accumulate(result, label, a, b, *, allow_pool_length_difference=False):
    tally = result.setdefault(label, {"tensor_count": 0, "exact_tensor_count": 0,
                                      "max_abs_float_delta": 0.0, "nonfloat_mismatches": 0,
                                      "shape_mismatches": 0, "nonfinite_float_entries": 0})
    tally["tensor_count"] += 1
    if a.shape != b.shape:
        if not allow_pool_length_difference:
            raise RuntimeError(f"Cache shape differs after crop: {label}")
        tally["shape_mismatches"] += 1
        common = min(a.shape[1], b.shape[1])
        a, b = a[:, :common], b[:, :common]
    else:
        if torch.equal(a, b):
            tally["exact_tensor_count"] += 1
            return
    if a.is_floating_point():
        finite = torch.isfinite(a) & torch.isfinite(b)
        tally["nonfinite_float_entries"] += finite.numel() - int(finite.sum())
        if a.numel():
            diff = (a.float() - b.float()).abs().masked_fill(~finite, 0)
            tally["max_abs_float_delta"] = max(tally["max_abs_float_delta"], float(diff.max()))
    else:
        tally["nonfloat_mismatches"] += 1


def compare_cache(reference, candidate, qsa_group_sizes=None, fields=STATE_FIELDS):
    qsa_group_sizes = qsa_group_sizes or {}
    if len(reference.layers) != len(candidate.layers):
        raise RuntimeError("Cache layer count differs after crop")
    length = int(reference.get_seq_length())
    if length != int(candidate.get_seq_length()):
        raise RuntimeError("Cache length differs after crop")
    result = {}
    for li, (base, treatment) in enumerate(zip(reference.layers, candidate.layers, strict=True)):
        for name in fields:
            original = getattr(base, name, None)
            changed = getattr(treatment, name, None)
            if type(original) is int or type(changed) is int:
                if original != changed:
                    raise RuntimeError(f"Cache position differs: {li}/{name}")
            first, second = dict(tensors(original)), dict(tensors(changed))
            if first.keys() != second.keys():
                raise RuntimeError(f"Cache schema differs after crop: {li}/{name}")
            for address in first:
                a, b = first[address], second[address]
                if a.dtype != b.dtype:
                    raise RuntimeError(f"Cache dtype differs after crop: {li}/{name}/{address}")
                if name == "compressed_states":
                    size = qsa_group_sizes.get(li)
                    if not size or a.ndim != 3 or b.ndim != 3 or a.shape[0::2] != b.shape[0::2]:
                        raise RuntimeError(f"Missing QSA configuration or invalid pool geometry: layer {li}")
                    complete = length // size
                    if min(a.shape[1], b.shape[1]) < complete:
                        raise RuntimeError(f"QSA is missing completed pools: layer {li}")
                    accumulate(result, "qsa_complete_pools", a[:, :complete], b[:, :complete])
                    accumulate(result, "qsa_masked_pools", a[:, complete:], b[:, complete:],
                               allow_pool_length_difference=True)
                    continue
                label = name
                if name == "conv_states":
                    if address == (2,):
                        label = "ple_tokens"
                    elif address == (1,) and (2,) in first:
                        label = "ple_conv"
                accumulate(result, label, a, b)
    return result


@torch.inference_mode()
def check_boundary(target, prompt, continuation, reject_after, eos):
    """Compare a cropped speculative forward against incremental clean states."""
    if reject_after not in (0, 1) or len(continuation) < reject_after + 2:
        raise ValueError("Need a reference through the deliberate rejection boundary")
    expected = continuation[:reject_after + 2]
    base = target.prefill(prompt)
    treatment = target.prefill(prompt)
    if target.ids(base.logits)[-1] != expected[0] or target.ids(treatment.logits)[-1] != expected[0]:
        raise RuntimeError("Prefill anchor differs")
    main_state = treatment.state
    if not main_state.is_croppable:
        raise RuntimeError("Live cache cannot restore an accepted boundary")
    wrong = (expected[-1] + 1) % treatment.logits.shape[-1]
    proposal = [*expected[:-1], wrong]
    main_state.activate_past_recording(recurrent_states_to_keep=len(proposal) - 1)
    result = target.forward(proposal, main_state)
    block_ids = target.ids(result.logits)
    expected_predictions = expected[1:]
    block_match = block_ids[:len(expected_predictions)] == expected_predictions
    main_state.crop(-1)
    for token in expected[:-1]:
        base = target.forward([token], base.state)
    model_layers = getattr(getattr(target, "model", None), "layers", ())
    qsa_groups = {
        i: int(indexer.compress_ratio) for i, layer in enumerate(model_layers)
        if (indexer := getattr(getattr(layer, "self_attn", None), "indexer", None)) is not None
    }
    counters = compare_cache(base.state, main_state, qsa_groups)
    ple_complete = counters.get("ple_tokens", {}).get("tensor_count") == 1
    discrete_match = not any(n["nonfloat_mismatches"] for n in counters.values())
    if int(base.state.get_seq_length()) != int(main_state.get_seq_length()):
        raise RuntimeError("Cache sequence mismatch after forced rejection")

    generated, clean_ids, boundary_logits, next_qsa = [], [], [], []
    reference_anchor = native_anchor = expected[-1]
    for _ in range(3):
        if reference_anchor in eos and native_anchor in eos:
            break
        observed_both = reference_anchor not in eos and native_anchor not in eos
        if reference_anchor not in eos:
            base = target.forward([reference_anchor], base.state)
            reference_anchor = target.ids(base.logits)[-1]
            clean_ids.append(reference_anchor)
        if native_anchor not in eos:
            main_state.activate_past_recording(recurrent_states_to_keep=0)
            altered = target.forward([native_anchor], main_state)
            main_state.crop(0)
            native_anchor = target.ids(altered.logits)[-1]
            generated.append(native_anchor)
        if observed_both:
            boundary_logits.append(float((base.logits.float() - altered.logits.float()).abs().max()))
            next_qsa.append(compare_cache(base.state, main_state, qsa_groups,
                                          fields=("compressed_states", "compression_tails")))
    return {"forced_rejection_after": reject_after, "candidate_rejected_id": wrong,
            "cache_fields": counters, "matching_continuation": generated, "clean_continuation": clean_ids,
            "native_boundary_predictions": block_ids[:len(expected_predictions)],
            "reference_boundary_predictions": expected_predictions,
            "token_match": block_match and discrete_match and ple_complete and generated == clean_ids,
            "ple_token_cache_observed": ple_complete,
            "qsa_group_sizes": qsa_groups, "post_rollback_qsa": next_qsa,
            "logit_linf": boundary_logits,
            "native_eos_id": next((token for token in [*block_ids[:len(expected_predictions)], *generated]
                                   if token in eos), None),
            "reference_eos_id": next((token for token in [*expected_predictions, *clean_ids] if token in eos), None)}
