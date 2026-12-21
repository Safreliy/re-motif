"""Synthetic open-pilot admission, exact budget and independent receipt joins."""
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mosaic22.q_open.main_admission import load_profiles, power_for, size


CONFIG = json.loads(Path(__file__).with_name("main-admission.json").read_bytes())
NOW = datetime.fromisoformat("2026-12-21T14:00:00+00:00")


def write(path, data):
    blob = json.dumps(data).encode("utf-8")
    path.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def open_fixture(folder):
    timing = {"stage": "pilot", "short_counted_as_quality": False, "arms": {}}
    scores = {"rows": [], "packages": {}}
    for domain, arms in CONFIG["domain_arm_order"].items():
        for arm in arms:
            name = f"{arm}-{domain}"
            package = f"Q-open-{name}-pilot"
            directory = folder / name
            directory.mkdir()
            ids = sorted(key for key in CONFIG["open_prompt_token_sha256"] if key.startswith(f"open-{domain}-"))
            rows = []
            for ordinal, key in enumerate(ids, 1):
                receipt_sha = hashlib.sha256(f"{name}-{ordinal}".encode()).hexdigest()
                out_sha = hashlib.sha256(name.encode()).hexdigest()
                row = {"case_id": key, "input_sha256": CONFIG["open_prompt_token_sha256"][key], "stop": "eos",
                       "tokens": 3, "elapsed_s": 9, "wall_s": 10, "ttft_s": 1, "decode_s": 7,
                       "terminal_eos_id": 248046, "case_sha256": receipt_sha, "output_token_sha256": out_sha}
                rows.append(row)
                scores["rows"].append({**row, "arm": arm, "completed": True, "receipt_sha256": receipt_sha,
                                       "response_s": 8, "strict": ordinal != 2 or arm == "dp6", "empty": False})
            plan_sha = hashlib.sha256(package.encode()).hexdigest()
            terminal = {"stage": "pilot", "package_id": package, "timeout_s": 180, "status": "complete",
                        "plan_sha256": plan_sha, "protocol_sha256": CONFIG["base_protocol_sha256"],
                        "missing": [], "timeouts": [], "mode": "generation",
                        "required_tokens": CONFIG["domain_ordered_caps"][domain], "profile_sha256": plan_sha,
                        "receipts": [row["case_sha256"] for row in rows]}
            terminal_sha = write(directory / "terminal.json", terminal)
            write(directory / "owner.json", {"plan_sha256": plan_sha})
            write(directory / "worker.json", {"startup_wall_s": 64.0})
            timing["arms"][name] = {
                "plan_sha256": plan_sha, "stage": "pilot", "status": "complete", "missing": [], "timeouts": [],
                "terminal_sha256": terminal_sha, "cases": rows,
            }
            scores["packages"][package] = {"plan": plan_sha, "terminal": terminal_sha, "status": "complete"}
    return timing, scores


class QMainAdmissionTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.timing, self.scored = open_fixture(self.folder)

    def profiles(self):
        return load_profiles(self.timing, self.scored, self.folder, CONFIG)

    def test_equal_families_exact_budget_and_domain_alternation(self):
        profiles = self.profiles()
        possible = size(profiles, 20000, 50, NOW, CONFIG)
        boundary = possible["candidates"][9]["eta_s"]
        self.assertEqual(boundary, 6 * (120 + 180 + 9 * 12.5) + 120 + 50)
        self.assertEqual(size(profiles, boundary, 50, NOW, CONFIG)["families_per_domain"], 10)
        self.assertEqual(size(profiles, boundary - .1, 50, NOW, CONFIG)["families_per_domain"], 9)
        self.assertEqual(possible["profiles_in_order"][:4], ["shared2001-sql", "dp6-sql", "dp6-python", "shared2001-python"])
        self.assertFalse(possible["implicit_authorization"])

    def test_numeric_join_requires_open_case_identity_and_independent_digest(self):
        first = self.timing["arms"]["shared2001-sql"]["cases"][0]
        for field, value in (("input_sha256", "0" * 64), ("output_token_sha256", "0" * 64), ("stop", "pilot_cap")):
            before = first[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                first[field] = value
                self.profiles()
            first[field] = before

    def test_missing_and_overrun_cannot_select_an_asymmetric_panel(self):
        baseline = self.profiles()
        removed = deepcopy(baseline)
        removed["dp6", "python"]["ready"] = False
        self.assertEqual(size(removed, 20000, 50, NOW, CONFIG)["families_per_domain"], 0)
        end = datetime.fromisoformat("2026-12-22T09:44:18+00:00")
        self.assertEqual(size(baseline, 20000, 50, end, CONFIG)["families_per_domain"], 0)
        write(self.folder / "dp6-sql/worker.json", {"startup_wall_s": 96.01})
        self.assertFalse(self.profiles()["dp6", "sql"]["ready"])

    def test_power_models_are_conditional_and_paired(self):
        result = size(self.profiles(), 20000, 45, NOW, CONFIG)["power"]
        self.assertAlmostEqual(result["open_pooled_discordance"], 1 / 3)
        self.assertEqual(result["pilot_strict_deltas_by_domain"]["sql"], [0, -1, 0])
        self.assertGreater(power_for(90, .10, .50), power_for(30, .10, .50))
        self.assertIsNone(power_for(30, .20, .10))
        self.assertIsNone(power_for(0, .20, .50))


if __name__ == "__main__":
    unittest.main()
