"""Trace the fixed P01 greedy divergence with one resident target."""
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
import torch

from mosaic22.c_spec.boundary import compare_cache
from mosaic22.draft.verify import decode, SuffixDraft
from mosaic22.model.fast_route import install


def snapshot_qsa(cache):
    layers = []
    for layer in cache.layers:
        buffers = {}
        for name in ("compressed_states", "compression_tails"):
            bank = getattr(layer, name, {})
            buffers[name] = {key: value.detach().clone() for key, value in bank.items()}
        layers.append(SimpleNamespace(**buffers))
    length = int(cache.get_seq_length())
    return SimpleNamespace(layers=layers, get_seq_length=lambda: length)


def capture(target, inputs, state, offset):
    hidden, routes = {}, {}
    if not 0 <= offset < len(inputs):
        raise ValueError("Selected token lies outside this call")

    def layer_hook(index):
        def remember(_, args, output):
            hidden[index] = output[0, offset].detach().clone()
        return remember

    def router_hook(index):
        def remember(_, args, output):
            _, probabilities, selected = output
            routes[index] = (selected[offset].detach().clone(), probabilities[offset].detach().clone())
        return remember

    with ExitStack() as stack:
        for i, stage in enumerate(target.model.layers):
            for module, callback in (
                (stage, layer_hook(i)), (stage.mlp.gate, router_hook(i)),
            ):
                handle = module.register_forward_hook(callback)
                stack.callback(handle.remove)
        frame = target.forward(inputs, state)
    return frame, {"logits": frame.logits[offset].detach().clone(), "hidden": hidden,
                   "routes": routes, "length": int(frame.state.get_seq_length()),
                   "qsa": snapshot_qsa(frame.state)}


def run_forced(target, prompt, outputs, index, width=1, mode="baseline"):
    state = target.prefill(prompt).state
    before = outputs[:index - width]
    if mode == "fast_history":
        with install(target.model):
            for token in before:
                state = target.forward([token], state).state
    else:
        for token in before:
            state = target.forward([token], state).state
    work = install(target.model) if mode in {"fast_local", "fast_history"} else nullcontext()
    with work:
        _, example = capture(target, outputs[index - width:index], state, width - 1)
    return example


class SuffixTrace:
    def __init__(self, target, prompt_length, output_positions):
        self.target = target
        self.expected_entries = {prompt_length + i - 1: i for i in output_positions}
        self.qsa_in = []
        self.calls = []
        self.sync = target.sync
        self.fork = target.fork
        self.prefill = target.prefill
        self.ids = target.ids

    def forward(self, inputs, state):
        initial = int(state.get_seq_length())
        relevant = next((entry for entry in sorted(self.expected_entries)
                         if initial <= entry < initial + len(inputs)), None)
        if relevant is None:
            return self.target.forward(inputs, state)
        offset = relevant - initial
        before = snapshot_qsa(state)
        frame, traced = capture(self.target, inputs, state, offset)
        self.calls.append({"input_ids": list(inputs), "selected_position_in_call": offset,
                           "entry_length": initial, "reported_output_position": self.expected_entries[relevant],
                           "trace": traced})
        self.qsa_in.append(before)
        return frame


def explain(reference, alternate, group_sizes, monitored):
    a, b = reference["logits"], alternate["logits"]
    values, ids = b.topk(2)
    result = {"top2_ids": ids.tolist(), "top2_logits": values.tolist(),
              "top2_margin": float(values[0] - values[1]), "argmax_id": int(b.argmax()),
              "fixed_id_logits": {token: float(b[token]) for token in monitored},
              "logits_max_abs_delta": float((a - b).abs().max())}
    result["first_hidden_difference"] = next((
        {"layer": i, "linf": float((state.float() - alternate["hidden"][i].float()).abs().max())}
        for i, state in reference["hidden"].items() if not torch.equal(state, alternate["hidden"][i])
    ), None)
    result["first_route_id_difference"] = next((
        {"layer": i, "reference": indices.tolist(), "candidate": alternate["routes"][i][0].tolist()}
        for i, (indices, probabilities) in reference["routes"].items()
        if not torch.equal(indices, alternate["routes"][i][0])
    ), None)
    result["first_route_weight_difference"] = next((
        {"layer": i, "linf": float((p.float() - alternate["routes"][i][1].float()).abs().max())}
        for i, (_, p) in reference["routes"].items() if not torch.equal(p, alternate["routes"][i][1])
    ), None)
    result["candidate_cache_length"] = alternate["length"]
    if reference["length"] == alternate["length"]:
        result["qsa_at_matched_length"] = compare_cache(
            reference["qsa"], alternate["qsa"], group_sizes, fields=("compressed_states", "compression_tails")
        )
    return result


@torch.inference_mode()
def diagnose(target, prompt, frozen_output, baseline_observed, frozen_suffix, frozen_accepted, index=8):
    if len(prompt) != 256 or len(frozen_output) != 9 or index != 8:
        raise ValueError("Unexpected immutable drift fixture")
    qsa_sizes = {
        i: int(idx.compress_ratio) for i, stage in enumerate(target.model.layers)
        if (idx := getattr(getattr(stage, "self_attn", None), "indexer", None)) is not None
    }
    if not qsa_sizes:
        raise RuntimeError("No actual QSA indexer found")
    frozen = frozen_output[:index]
    names = {
        "clean_repetition_1": run_forced(target, prompt, frozen, index),
        "clean_repetition_2": run_forced(target, prompt, frozen, index),
        "fast_route_last_single_step": run_forced(target, prompt, frozen, index, mode="fast_local"),
        "fast_route_through_prefix": run_forced(target, prompt, frozen, index, mode="fast_history"),
        "unchanged_block_2": run_forced(target, prompt, frozen, index, width=2),
        "unchanged_block_3": run_forced(target, prompt, frozen, index, width=3),
    }
    first = names["clean_repetition_1"]
    fixed = (49265, 353)
    audit = {name: explain(first, value, qsa_sizes, fixed) for name, value in names.items()}
    historical_next = 1
    accepted_positions = []
    for accepted in frozen_accepted:
        if accepted:
            accepted_positions.append(historical_next + accepted)
        historical_next += 1 + accepted
    traced_positions = {*accepted_positions, index}
    tracked = SuffixTrace(target, len(prompt), traced_positions)
    observed = decode(tracked, prompt, index, set(), SuffixDraft(), k=2, timeout_s=90)
    if observed["stop"] == "timeout":
        return {"suffix_stop": "timeout", "suffix_output": observed["output_ids"],
                "forced_arms": audit, "suffix_proposal_lengths": observed["proposal_lengths"],
                "suffix_accepted_lengths": observed["accepted_lengths"]}
    suffix_calls = []
    for call, entry in zip(tracked.calls, tracked.qsa_in, strict=True):
        expected_prefix = frozen[:call["entry_length"] - len(prompt)]
        expected_state = target.prefill(prompt).state
        for token in expected_prefix:
            expected_state = target.forward([token], expected_state).state
        qsa_before = compare_cache(
            snapshot_qsa(expected_state), entry, qsa_sizes, fields=("compressed_states", "compression_tails")
        )
        output_position = call["reported_output_position"]
        clean_prediction = first if output_position == index else run_forced(target, prompt, frozen, output_position)
        suffix_calls.append({k: v for k, v in call.items() if k != "trace"} | {
            "prediction": explain(clean_prediction, call["trace"], qsa_sizes, fixed),
            "reference_at_position": explain(clean_prediction, clean_prediction, qsa_sizes, fixed),
            "qsa_entry_matched_length": qsa_before,
        })
    return {"output_position": index, "competing_token_ids": list(fixed), "qsa_group_sizes": qsa_sizes,
            "forced_arms": audit, "suffix_calls": suffix_calls,
            "baseline_output": baseline_observed["output_ids"], "frozen_output": frozen_output,
            "suffix_output": observed["output_ids"], "suffix_historical_output": frozen_suffix,
            "suffix_proposal_lengths": observed["proposal_lengths"],
            "suffix_accepted_lengths": observed["accepted_lengths"],
            "suffix_historical_accepted_lengths": frozen_accepted,
            "suffix_stop": observed["stop"]}
