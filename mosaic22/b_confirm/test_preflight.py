"""Regression cases for separate per-arm B admission and restart."""
from copy import deepcopy
import unittest
from mosaic22.b_confirm.preflight import check, verify_case_admission


def example(decode=7.0):
    return {"stop": "pilot_cap", "wall_s": 70.0, "observed_real_eos": False, "tokens": 17,
            "observed_arms": [{"arm": arm, "wall_s": 14.0, "decode_s": decode, "decoded_tokens": 16}
                              for arm in ("target", "fused", "fused", "target")]}


class BAdmissionTest(unittest.TestCase):
    def test_slow_arm_refused_even_though_group_fits(self):
        slow = example(12.0)
        self.assertEqual(slow["observed_arms"][0]["decode_s"] * 8, 96.0)
        self.assertLess(check([slow], "pilot", 129, 120, 420)["worst_abba_s"], 420)
        with self.assertRaisesRegex(ValueError, "worst arm .*85s"):
            check([slow], "pilot", 129, 85, 420)

    def test_restart_rechecks_and_does_not_accept_old_success(self):
        valid = example()
        case = {"stage": "pilot", "arm_timeout_s": 85, "case_timeout_s": 420,
                "admission_evidence": [valid], "admission_budget": check([valid], "pilot", 129, 85, 420)}
        self.assertEqual(verify_case_admission(case, 129), case["admission_budget"])
        altered = deepcopy(case)
        altered["admission_evidence"][0] = example(12.0)
        with self.assertRaisesRegex(ValueError, "worst arm .*85s"):
            verify_case_admission(altered, 129)

    def test_main_per_arm_margin(self):
        complete = example()
        complete.update(stop="fixed", tokens=129, wall_s=310.0)
        for arm in complete["observed_arms"]:
            arm.update(wall_s=70.0, decode_s=68.0, decoded_tokens=128)
        self.assertLess(check([complete] * 3, "main", 129, 90, 420)["worst_abba_s"], 420)
        with self.assertRaisesRegex(ValueError, "87.500s/85s"):
            check([complete] * 3, "main", 129, 85, 420)


if __name__ == "__main__":
    unittest.main()
