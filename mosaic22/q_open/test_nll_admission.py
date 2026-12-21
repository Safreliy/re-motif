"""Independent time caps and exact source matching for Q reference NLL."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mosaic22.q_open.main_admission import load_profiles, size
from mosaic22.q_open.nll_admission import joint, verify_nll
from mosaic22.q_open.test_main_admission import CONFIG, NOW, open_fixture


NLL = json.loads(Path(__file__).with_name("nll-admission.json").read_bytes())


def fixture():
    evidence = {"open_reference_tokens_sha256": NLL["open_reference_tokens_sha256"], "profiles": []}
    for domain, arms in CONFIG["domain_arm_order"].items():
        names = sorted(case for case in CONFIG["open_prompt_token_sha256"] if case.startswith(f"open-{domain}-"))
        for arm in arms:
            rows = []
            evidence["profiles"].append({"arm": arm, "domain": domain, "scores": rows,
                                         "worker_sha256": "1" * 64, "terminal_sha256": "2" * 64,
                                         "owner_sha256": "3" * 64, "plan_sha256": "4" * 64,
                                         "startup_wall_s": 65, "startup_s": 120, "timeout_s": 180})
            for case in names:
                target_sha = hashlib.sha256(case.encode()).hexdigest()
                rows.append({"case_id": case, "input_sha256": CONFIG["open_prompt_token_sha256"][case],
                             "target_token_sha256": target_sha, "combined_sha256": "6" * 64,
                             "case_sha256": "7" * 64, "tokens": 3, "prefill_tokens": 64,
                             "elapsed_s": 5, "wall_s": 5, "nll_sum": 3})
    return evidence


class QNLLAdmissionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        timing, scored = open_fixture(root)
        profiles = load_profiles(timing, scored, root, CONFIG)
        self.generation = size(profiles, 12000, 3600, NOW, CONFIG)
        self.generation["admission_sha256"] = NLL["generation_admission_sha256"]
        self.evidence = fixture()

    def profiles(self):
        return verify_nll(self.evidence, CONFIG, NLL)

    def test_selects_largest_balanced_n_under_both_caps(self):
        result = joint(self.generation, self.profiles(), CONFIG, NLL)
        self.assertEqual(result["families_per_domain"], 30)
        boundary = result["candidates"][9]["nll_eta_s"]
        self.assertEqual(boundary, 6 * (120 + 180 + 9 * 6.25) + 120)
        lock = deepcopy(NLL)
        lock["nll_max_gpu_s"] = boundary
        self.generation["separate_nll_reserve_s"] = boundary
        for row in self.generation["candidates"]:
            row["eta_s"] -= 3600 - boundary
        sized = joint(self.generation, self.profiles(), CONFIG, lock)
        self.assertEqual(sized["families_per_domain"], 10)

    def test_aggregate_fit_cannot_borrow_generation_allocation(self):
        for profile in self.evidence["profiles"]:
            profile["scores"][0].update(wall_s=20, elapsed_s=20)
        result = joint(self.generation, self.profiles(), CONFIG, NLL)
        self.assertEqual(result["families_per_domain"], 12)
        oversized = result["candidates"][-1]
        self.assertGreater(oversized["nll_eta_s"], 3600)
        self.assertLess(oversized["nll_eta_s"] + oversized["generation_eta_s"], 12000)

    def test_disagreeing_target_or_limit_is_rejected(self):
        first = self.evidence["profiles"][0]
        first["timeout_s"] = 181
        with self.assertRaisesRegex(ValueError, "limits"):
            self.profiles()
        first["timeout_s"] = 180
        first["scores"][0]["target_token_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "targets differ"):
            self.profiles()

    def test_margin_checks_both_clocks_and_all_profiles(self):
        first = self.evidence["profiles"][0]
        first["scores"][0].update(elapsed_s=144.01, wall_s=144)
        result = joint(self.generation, self.profiles(), CONFIG, NLL)
        self.assertEqual(result["families_per_domain"], 0)
        first["scores"][0].update(elapsed_s=144, wall_s=144)
        self.assertTrue(self.profiles()[first["arm"], first["domain"]]["ready"])
        self.evidence["profiles"].pop()
        with self.assertRaisesRegex(ValueError, "All six"):
            self.profiles()


if __name__ == "__main__":
    unittest.main()
