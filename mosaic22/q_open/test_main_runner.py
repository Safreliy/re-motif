"""Synthetic full Q panel and matched, separately budgeted replay."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from mosaic22.model.runtime import token_sha
from mosaic22.q_open.main_plan import CAPS, FAMILIES, build_plan, census, jobs_for, schedule
from mosaic22.q_open.main_replay import recalculate
from mosaic22.q_open.main_worker import validate_jobs


def fixture():
    cases, refs = [], {}
    for d, domain in enumerate(CAPS):
        for i in range(1, FAMILIES + 1):
            ids = [1000 + d * 100 + i, 75]
            case = f"sealed-{domain}-{i:02d}"
            cases.append({"case_id": case, "input_ids": ids, "input_sha256": token_sha(ids), "render_sha256": "1" * 64})
            answer = [i, 40]
            refs[case] = {"case_id": case, "input_sha256": token_sha(ids), "target_ids": answer,
                          "target_sha256": token_sha(answer), "combined_sha256": token_sha([*ids, *answer])}
    return census(cases), refs


class QMainRunnerTest(unittest.TestCase):
    def test_exact_180_generation_and_180_reference_tasks(self):
        cases, refs = fixture()
        generated = seen_nll = 0
        for arm, domain in schedule():
            outputs = jobs_for(cases, arm, domain, "generation")
            self.assertEqual(validate_jobs(outputs, SimpleNamespace(checkpoint=None, checkpoint_sha256=None)),
                             (arm, domain, "generation"))
            plan = build_plan(arm, domain, "generation", outputs, "Q-test-gen", "1" * 64, "2" * 64, "3" * 64, "4" * 64)
            self.assertEqual(plan["required_tokens"], CAPS[domain])
            self.assertEqual(plan["series_s"], 8400)
            self.assertTrue(all("target_ids" not in row and row["mode"] == "main" for row in plan["tasks"]))
            answers = jobs_for(cases, arm, domain, "reference_nll", refs)
            nll = build_plan(arm, domain, "reference_nll", answers, "Q-test-nll", "1" * 64, "2" * 64,
                             "3" * 64, "4" * 64, "5" * 64)
            self.assertEqual(nll["required_tokens"], 2)
            self.assertEqual(nll["series_s"], 3600)
            self.assertTrue(nll["reference_nll"])
            self.assertEqual(nll["prior"]["manifest"], f"Q-OPEN-d8131da-nll/manifest-{arm}-{domain}.json")
            self.assertEqual([r["input_sha256"] for r in answers], [r["input_sha256"] for r in outputs])
            generated += len(plan["tasks"])
            seen_nll += len(nll["tasks"])
        self.assertEqual((generated, seen_nll), (180, 180))

    def test_generation_refuses_labels_or_reordered_inputs(self):
        cases, _ = fixture()
        tasks = jobs_for(cases, "dp6", "sql", "generation")
        proof_args = SimpleNamespace(checkpoint=None, checkpoint_sha256=None)
        with self.assertRaisesRegex(ValueError, "schedule"):
            validate_jobs(list(reversed(tasks)), proof_args)
        tasks[0]["target_ids"] = [5]
        with self.assertRaisesRegex(ValueError, "reference"):
            validate_jobs(tasks, proof_args)

    def test_recalculate_keeps_missing_operational_and_content_denominators_separate(self):
        census_rows, refs = fixture()
        generations, nll = {}, {}
        for arm, domain in schedule():
            responses, ordered = {}, {}
            answers = {}
            for row in jobs_for(census_rows, arm, domain, "generation"):
                case = row["case_id"]
                ordered[case] = row["input_sha256"]
                success = arm == "shared2001"
                responses[case] = {"completed": True, "stop": "eos", "tokens": 2, "strict": success,
                                   "empty": False, "extracted": True, "format": success, "ttft_s": 1., "response_s": 2.}
                ref = refs[case]
                answers[case] = {"completed": True, "stop": "fixed", "tokens": 2,
                                 "input_sha256": ref["input_sha256"], "target_token_sha256": ref["target_sha256"],
                                 "combined_sha256": ref["combined_sha256"], "nll_sum": 1. if success else 2.}
            generations[arm, domain] = responses, ordered
            nll[arm, domain] = answers, ordered
        generations["shared2001", "sql"][0].pop("sealed-sql-30")
        generation = recalculate(generations, nll)
        sql = generation["domains"]["sql"]
        self.assertEqual((len(sql["completed_matched_pairs"]), sql["generation"]["shared2001"]["missing"]), (29, 1))
        self.assertEqual(sql["paired_content"]["strict"]["ci95"], [1., 1.])
        self.assertAlmostEqual(sql["generation"]["shared2001"]["strict_operational_rate"], 29 / 30)
        self.assertEqual(sql["nll_delta_per_token"], -.5)
        broken = deepcopy(nll)
        broken["shared2001", "sql"][0]["sealed-sql-01"]["target_token_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "targets differ"):
            recalculate(generations, broken)


if __name__ == "__main__":
    unittest.main()
