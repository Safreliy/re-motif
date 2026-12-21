"""Greedy generation with a block verifier and a transactional target cache."""
from dataclasses import dataclass
from time import perf_counter


@dataclass
class Frame:
    state: object
    hidden: object
    logits: object


class VerificationMismatch(RuntimeError):
    def __init__(self, predicted, replayed, offset, retained):
        super().__init__("Verification changed after cache rollback")
        self.predicted = predicted
        self.replayed = replayed
        self.offset = offset
        self.retained = retained


def accepted_prefix(drafts, predictions):
    """Predictions are shifted by one: row zero follows the pending anchor."""
    for index, (draft, target) in enumerate(zip(drafts, predictions, strict=False)):
        if draft != target:
            return index
    return len(drafts)


def decode(target, prompt, steps, eos, draft=None, k=1, timeout_s=None):
    """Return one anchor from prefill followed by at most steps decode tokens.

    Target owns the full cache state. A speculative fork is isolated from the
    accepted state. On rejection only the retained input prefix is replayed.
    An EOS ends the committed sequence, including the terminal token.
    """
    if not prompt or steps < 0 or k not in {1, 2, 3, 4, 8}:
        raise ValueError("Invalid decode request")
    ttft_start = perf_counter()
    first = target.prefill(prompt)
    anchor = target.ids(first.logits)[-1]
    ttft = perf_counter() - ttft_start
    deadline = None if timeout_s is None else ttft_start + timeout_s
    timed_out = deadline is not None and perf_counter() >= deadline
    generated = [anchor]
    accepted, proposed = 0, 0
    proposal_lengths, accepted_lengths = [], []
    iterations, steps_s = [], []
    draft_s, verify_s, rollback_s, fork_s = 0.0, 0.0, 0.0, 0.0
    frame = first
    decode_start = perf_counter()
    while len(generated) <= steps and generated[-1] not in eos and not timed_out:
        started = perf_counter()
        anchor = generated[-1]
        proposals = []
        if draft is not None and len(generated) < steps:
            proposals = list(draft.propose(
                frame, [*prompt, *generated], min(k, steps - len(generated)), eos,
            ))
            target.sync()
            draft_s += perf_counter() - started
        if len(proposals) > min(k, steps - len(generated)):
            raise ValueError("Draft overran decode budget")
        block = [anchor, *proposals]
        state = frame.state
        if proposals:
            tick = perf_counter()
            state = target.fork(state)
            target.sync()
            fork_s += perf_counter() - tick

        tick = perf_counter()
        verified = target.forward(block, state)
        predictions = target.ids(verified.logits)
        if len(predictions) != len(block):
            raise RuntimeError("Verifier must emit one prediction per input token")
        verify_s += perf_counter() - tick
        count = accepted_prefix(proposals, predictions)
        proposed += len(proposals)
        accepted += count
        if proposals:
            proposal_lengths.append(len(proposals))
            accepted_lengths.append(count)

        before = len(generated)
        remaining = steps + 1 - before
        for token in predictions[:min(count + 1, remaining)]:
            generated.append(token)
            if token in eos:
                break

        terminal = len(generated) > steps or generated[-1] in eos
        if not terminal and count < len(proposals):
            tick = perf_counter()
            frame = target.forward(block[:count + 1], frame.state)
            replayed = target.ids(frame.logits)
            if replayed != predictions[:count + 1]:
                raise VerificationMismatch(predictions[:count + 1], replayed, before - 1, count + 1)
            rollback_s += perf_counter() - tick
        elif not terminal:
            frame = verified
        elapsed = perf_counter() - started
        iterations.append(elapsed)
        emitted = len(generated) - before
        steps_s.extend([elapsed / emitted] * emitted)
        timed_out = deadline is not None and perf_counter() >= deadline
    elapsed = perf_counter() - decode_start
    return {
        "output_ids": generated,
        "stop": "timeout" if timed_out else "eos" if generated[-1] in eos else "fixed",
        "ttft_s": ttft,
        "decode_s": elapsed,
        "decoded_tokens": len(generated) - 1,
        "iterator_s": iterations,
        "step_s": steps_s,
        "draft_s": draft_s,
        "fork_s": fork_s,
        "verify_s": verify_s,
        "rollback_s": rollback_s,
        "proposed": proposed,
        "accepted": accepted,
        "proposal_lengths": proposal_lengths,
        "accepted_lengths": accepted_lengths,
    }


class SuffixDraft:
    """Longest matching suffix with deterministic most-recent resolution."""
    def __init__(self, maximum=8):
        self.maximum = maximum

    def propose(self, frame, history, count, eos):
        for size in range(min(self.maximum, len(history) - 1), 0, -1):
            suffix = history[-size:]
            for start in range(len(history) - size - 1, -1, -1):
                if history[start:start + size] == suffix:
                    proposals = []
                    for token in history[start + size:start + size + count]:
                        proposals.append(token)
                        if token in eos:
                            break
                    return proposals
        return []
