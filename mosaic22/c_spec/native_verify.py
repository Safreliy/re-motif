"""Greedy block verification using the installed cache's recorded-boundary API."""
from time import perf_counter
from mosaic22.draft.verify import Frame, accepted_prefix


def decode_recorded(target, prompt, steps, eos, draft, k, timeout_s=None):
    if not prompt or steps < 0 or k not in {1, 2, 3, 4, 8}:
        raise ValueError("Invalid native verification request")
    ttft_start = perf_counter()
    frame = target.prefill(prompt)
    outputs = [target.ids(frame.logits)[-1]]
    ttft = perf_counter() - ttft_start
    deadline = None if timeout_s is None else ttft_start + timeout_s
    state = frame.state
    if not state.is_croppable:
        raise RuntimeError("The live hybrid cache does not support full rollback")
    draft_s, verify_s, crop_s = 0.0, 0.0, 0.0
    proposal_lengths, accepted_lengths, iterations, steps_s = [], [], [], []
    timed_out = deadline is not None and perf_counter() >= deadline
    decode_start = perf_counter()
    while len(outputs) <= steps and outputs[-1] not in eos and not timed_out:
        iteration = tick = perf_counter()
        before = len(outputs)
        cap = min(k, steps - before)
        proposals = list(draft.propose(frame, [*prompt, *outputs], cap, eos)) if cap else []
        if len(proposals) > cap:
            raise RuntimeError("Draft overran commit budget")
        target.sync()
        draft_s += perf_counter() - tick

        tick = perf_counter()
        previous = int(state.get_seq_length())
        block = [outputs[-1], *proposals]
        state.activate_past_recording(recurrent_states_to_keep=len(proposals))
        verified = target.forward(block, state)
        predictions = target.ids(verified.logits)
        if verified.state is not state or len(predictions) != len(block):
            raise RuntimeError("Target did not return one live-cache prediction per position")
        verify_s += perf_counter() - tick
        accepted = accepted_prefix(proposals, predictions)
        if proposals:
            proposal_lengths.append(len(proposals))
            accepted_lengths.append(accepted)

        for token in predictions[:min(accepted + 1, steps + 1 - len(outputs))]:
            outputs.append(token)
            if token in eos:
                break

        terminal = len(outputs) > steps or outputs[-1] in eos
        if not terminal:
            begin = perf_counter()
            state.crop(-(len(proposals) - accepted))
            if int(state.get_seq_length()) != previous + accepted + 1:
                raise RuntimeError("Native crop did not restore the accepted boundary")
            target.sync()
            crop_s += perf_counter() - begin
            frame = Frame(state, verified.hidden[accepted:accepted + 1], verified.logits[accepted:accepted + 1])
        elapsed = perf_counter() - iteration
        iterations.append(elapsed)
        emitted = len(outputs) - before
        steps_s.extend([elapsed / emitted] * emitted)
        timed_out = deadline is not None and perf_counter() >= deadline
    decode_s = perf_counter() - decode_start
    return {"output_ids": outputs, "stop": "timeout" if timed_out else "eos" if outputs[-1] in eos else "fixed",
            "decoded_tokens": len(outputs) - 1, "ttft_s": ttft, "decode_s": decode_s,
            "draft_s": draft_s, "verify_s": verify_s, "crop_s": crop_s, "fork_s": 0.0, "rollback_s": 0.0,
            "iterator_s": iterations, "step_s": steps_s, "proposed": sum(proposal_lengths),
            "accepted": sum(accepted_lengths), "proposal_lengths": proposal_lengths,
            "accepted_lengths": accepted_lengths, "recorded_native_crop": True}


def draft_budget(target_tps, emitted, elapsed_s):
    if target_tps <= 0 or emitted <= 0 or elapsed_s < 0:
        raise ValueError("Invalid measured phases")
    return {"break_even_tokens_this_iteration": target_tps * elapsed_s,
            "draft_budget_s_for_10_percent": emitted / (target_tps * 1.10) - elapsed_s}
