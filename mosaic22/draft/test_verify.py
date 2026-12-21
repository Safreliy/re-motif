"""Regression for wrong proposals, retained-prefix replay and EOS."""
from copy import deepcopy
import unittest

from mosaic22.draft.verify import Frame, decode


class MutableTarget:
    def __init__(self):
        self.calls = []
        self.forks = 0

    def sync(self):
        pass

    def fork(self, state):
        self.forks += 1
        return deepcopy(state)

    def ids(self, output):
        return output

    def prefill(self, prompt):
        return self.forward(prompt, {"tokens": [], "ple": []})

    def forward(self, tokens, state):
        self.calls.append(tuple(tokens))
        logits = []
        for token in tokens:
            state["tokens"].append(token)
            state["ple"].append(token)
            state["ple"] = state["ple"][-2:]
            logits.append((sum(state["ple"]) + len(state["tokens"])) % 11)
        return Frame(state, None, logits)


class WrongDraft:
    def propose(self, frame, history, count, eos):
        return [0] * count


class GreedyDraft:
    def propose(self, frame, history, count, eos):
        tokens = history.copy()
        draft = []
        for _ in range(count):
            draft.append((sum(tokens[-2:]) + len(tokens)) % 11)
            if draft[-1] in eos:
                break
            tokens.append(draft[-1])
        return draft


class VerifyTest(unittest.TestCase):
    def test_partial_prefix_and_rollback(self):
        target = MutableTarget()
        expected = decode(MutableTarget(), [1, 2, 3], 12, set())
        result = decode(target, [1, 2, 3], 12, set(), WrongDraft(), 4)
        self.assertEqual(expected["output_ids"], result["output_ids"])
        self.assertGreater(result["rollback_s"], 0)
        self.assertGreater(target.forks, 0)
        self.assertIn(5, map(len, target.calls))

    def test_all_accepted_with_eos_and_exact_cap(self):
        for steps, eos in ((1, {8}), (100, {7}), (9, set())):
            expected = decode(MutableTarget(), [1, 2, 3], steps, eos)
            result = decode(MutableTarget(), [1, 2, 3], steps, eos, GreedyDraft(), 8)
            self.assertEqual(expected["output_ids"], result["output_ids"])
            self.assertEqual(expected["stop"], result["stop"])
            self.assertEqual(result["accepted"], result["proposed"])
            self.assertEqual(len(result["step_s"]), result["decoded_tokens"])


if __name__ == "__main__":
    unittest.main()
