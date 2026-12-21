"""Property checks of the rollback boundary, mismatch and EOS bookkeeping."""
import unittest
from mosaic22.c_spec.native_verify import decode_recorded
from mosaic22.draft.verify import Frame, decode


class Cache:
    is_croppable = True

    def __init__(self):
        self.tokens = []
        self.ple = []
        self.recorded = []
        self.limit = 0

    def get_seq_length(self):
        return len(self.tokens)

    def activate_past_recording(self, recurrent_states_to_keep):
        self.limit = recurrent_states_to_keep

    def crop(self, remove):
        if not -self.limit <= remove <= 0:
            raise ValueError("Missing recurrent history")
        if remove:
            self.ple = self.recorded[remove]
            del self.tokens[remove:]
        self.recorded.clear()


class Target:
    def __init__(self):
        self.requests = []

    def ids(self, logits):
        return logits

    def sync(self):
        pass

    def prefill(self, prompt):
        return self.forward(prompt, Cache())

    def forward(self, tokens, state):
        self.requests.append(len(tokens))
        pred = []
        for number in tokens:
            state.recorded.append(state.ple[:])
            state.tokens.append(number)
            state.ple = [*state.ple[-1:], number]
            pred.append((sum(state.ple) + len(state.tokens)) % 13)
        return Frame(state, state.tokens[-len(tokens):], pred)


class Wrong:
    def propose(self, frame, history, count, eos):
        return [0] * count


class Ideal:
    def propose(self, frame, history, count, eos):
        tokens = list(history)
        result = []
        for _ in range(count):
            nxt = (sum(tokens[-2:]) + len(tokens)) % 13
            result.append(nxt)
            tokens.append(nxt)
            if nxt in eos:
                break
        return result


class NativeTest(unittest.TestCase):
    def test_bad_and_ideal_paths_match_sequential(self):
        for proposal in (Wrong(), Ideal()):
            for eos in (set(), {11}):
                for k in (1, 2, 3, 4, 8):
                    target = Target()
                    reference = decode(Target(), [1, 3, 5], 24, eos)
                    actual = decode_recorded(target, [1, 3, 5], 24, eos, proposal, k)
                    self.assertEqual(reference["output_ids"], actual["output_ids"])
                    self.assertEqual(reference["stop"], actual["stop"])
                    self.assertEqual(actual["rollback_s"], 0)
                    self.assertEqual(len(actual["step_s"]), actual["decoded_tokens"])
                    self.assertEqual(len(target.requests), 1 + len(actual["iterator_s"]))

    def test_explicit_cache_boundary_diagnostic(self):
        from types import SimpleNamespace
        import torch
        from mosaic22.c_spec.boundary import check_boundary

        class TensorCache(Cache):
            @property
            def layers(self):
                ple = torch.tensor(self.ple, dtype=torch.long)
                recurrent = torch.tensor(sum(self.tokens), dtype=torch.float32)
                return [SimpleNamespace(conv_states=[None, None, ple], recurrent_states=[recurrent])]

        class TensorTarget(Target):
            def ids(self, logits):
                return logits.argmax(-1).tolist()

            def prefill(self, prompt):
                return self.forward(prompt, TensorCache())

            def forward(self, tokens, state):
                base = super().forward(tokens, state)
                logits = torch.nn.functional.one_hot(torch.tensor(base.logits), num_classes=13).float()
                return Frame(state, torch.tensor(base.hidden), logits)

        prefix = [1, 3, 5]
        reference = decode(TensorTarget(), prefix, 12, set())
        for count in (0, 1):
            audited = check_boundary(TensorTarget(), prefix, reference["output_ids"], count, set())
            self.assertEqual(audited["forced_rejection_after"], count)
            self.assertEqual(audited["matching_continuation"], reference["output_ids"][count + 2:count + 5])
            self.assertEqual(audited["cache_fields"]["ple_tokens"]["exact_tensor_count"], 1)

    def test_compressed_visible_and_masked_pools(self):
        from types import SimpleNamespace
        import torch
        from mosaic22.c_spec.boundary import compare_cache

        def fake(pool):
            layer = SimpleNamespace(
                compressed_states={"indexer": torch.tensor(pool).reshape(1, -1, 1)},
                compression_tails={"indexer": torch.zeros((1, 4, 1))},
            )
            return SimpleNamespace(layers=[layer], get_seq_length=lambda: 9)

        base = fake([1.0, 2.0, 3.0])
        candidate = fake([1.0, 2.0, 40.0])
        outcome = compare_cache(base, candidate, {0: 4})
        self.assertEqual(outcome["qsa_complete_pools"]["exact_tensor_count"], 1)
        self.assertEqual(outcome["qsa_masked_pools"]["max_abs_float_delta"], 37.0)
        self.assertEqual(outcome["compression_tails"]["exact_tensor_count"], 1)
        short = compare_cache(base, fake([1.0, 2.0]), {0: 4})
        self.assertEqual(short["qsa_masked_pools"]["shape_mismatches"], 1)
        with self.assertRaisesRegex(RuntimeError, "missing completed pools"):
            compare_cache(base, fake([1.0]), {0: 4})


if __name__ == "__main__":
    unittest.main()
