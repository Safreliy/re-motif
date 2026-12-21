"""Check E-02 ETA boundaries and explicitly limited pilot precision."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mosaic22.external.e02_admission import ARMS, decide, pilot


CONFIG = json.loads(Path(__file__).with_name("e02-admission.json").read_bytes())
NOW = datetime.fromisoformat("2026-12-21T14:00:00+00:00")


def pilot_fixture():
    return {
        layer: {"layer": layer, "fits_unchanged_caps": True, "startup_cap_s": 300, "case_cap_s": 180,
                "guarded_case_s": 25 + layer * .25, "case": [
                    {"scores": {arm: {"nll_sum": 10 + i * (arm == "shared")} for arm in ARMS}}
                    for i in range(3)
                ]}
        for layer in (0, 20, 39)
    }


class AdmissionTest(unittest.TestCase):
    def test_selects_largest_balanced_prefix_at_each_cost_boundary(self):
        pilots = pilot_fixture()
        all_sizes = decide(pilots, 100000, NOW, CONFIG)["candidates"]
        for i, size in enumerate(all_sizes):
            cost = size["eta_s"]
            expected_cost = 3 * (300 + 180) + (size["families"] - 1) * (25 + 30 + 34.75) + 300 + 34.75
            self.assertEqual(cost, expected_cost)
            full = decide(pilots, cost, NOW, CONFIG)
            smaller = decide(pilots, cost - .01, NOW, CONFIG)
            self.assertEqual(full["selected_closed_balanced_prefix_count"], size["families"])
            self.assertEqual(smaller["selected_closed_balanced_prefix_count"], 0 if i == 0 else size["families"] - 3)
            self.assertFalse(full["implicit_authorization"])

    def test_cutoff_and_single_bad_layer_block_selection(self):
        pilots = pilot_fixture()
        near_cutoff = datetime.fromisoformat("2026-12-22T09:44:00+00:00")
        self.assertEqual(decide(pilots, 100000, near_cutoff, CONFIG)["status"], "open_pilot_only")
        pilots[20]["fits_unchanged_caps"] = False
        self.assertEqual(decide(pilots, 100000, NOW, CONFIG)["status"], "open_pilot_only")
        del pilots[20]
        with self.assertRaisesRegex(ValueError, "all three"):
            decide(pilots, 100000, NOW, CONFIG)

    def test_precision_cannot_be_estimated_within_strata(self):
        contrast = "shared_minus_q4_0_layer"
        report = decide(pilot_fixture(), 20000, NOW, CONFIG)["precision_nat_per_token"]
        cell = report["three_layer_equal_weight"][contrast]
        self.assertIsNone(cell["within_stratum_sd"])
        self.assertIsNone(cell["stratified_pilot_ci95"])
        values = cell["mde_at_80_percent"]
        self.assertGreater(values[9]["pooled_sd"], values[18]["pooled_sd"])
        self.assertEqual(values[18]["double_sd"], 2 * values[18]["pooled_sd"])
        self.assertIsNone(report["L0"]["pruned_minus_q4_0_layer"]["mde_at_80_percent"])


class RealReceiptRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = os.environ.get("MOSAIC22_E02_OPEN_L0", "mosaic22/results/E-02-L0-open-pilot")
        cls.source = Path(source)
        if not (cls.source / "pilot/terminal.json").is_file():
            raise unittest.SkipTest("Pass the actual L0 receipt directory in MOSAIC22_E02_OPEN_L0")
        cls.lock = json.loads(Path(__file__).with_name("e02-open.json").read_bytes())

    def checked(self, *, change_case=None, change_manifest=None):
        def read(path):
            return json.loads((self.source / path).read_bytes())

        def write(directory, name, data):
            raw = json.dumps(data, sort_keys=True).encode("utf-8")
            (directory / name).write_bytes(raw)
            return hashlib.sha256(raw).hexdigest()

        manifest = read("plans/manifest-pilot.json")
        terminal = read("pilot/terminal.json")
        cases = [read(f"pilot/case-{i:05d}.json") for i in range(len(terminal["receipts"]))]
        if change_manifest:
            change_manifest(manifest, terminal)
        if change_case:
            change_case(cases[0]["row"])
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            new_plan = write(directory, "manifest.json", manifest)
            terminal["plan_sha256"] = new_plan
            for i, receipt in enumerate(cases):
                receipt["plan_sha256"] = new_plan
                terminal["receipts"][i] = write(directory, f"case-{i:05d}.json", receipt)
            write(directory, "terminal.json", terminal)
            write(directory, "worker.json", read("pilot/worker.json"))
            return pilot(directory / "terminal.json", directory / "manifest.json", self.lock, CONFIG)

    def test_honest_receipts_pass(self):
        actual = self.checked()
        self.assertTrue(actual["fits_unchanged_caps"])
        self.assertEqual(actual["preparation_sha256"],
                         "dbbae8a33a9906c8a1f4e132732e601a9db3919cffcaf3497feb5902164de63c")

    def test_resealed_wrong_input_or_output_token_digest_is_refused(self):
        for name in ("token_sha256", "output_token_sha256"):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "paired-arm binding"):
                self.checked(change_case=lambda row: row.update({name: "0" * 64}))

    def test_resealed_semantic_preparation_change_is_refused(self):
        def change(row):
            row["preparation"]["shared"]["repair_tensors"]["mask"]["dtype"] = "torch.int8"

        with self.assertRaisesRegex(ValueError, "preparation SHA"):
            self.checked(change_case=change)

    def test_resealed_caps_are_frozen(self):
        for name in ("startup_s", "timeout_s"):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, "fixed open pilot"):
                self.checked(change_manifest=lambda manifest, terminal:
                             (manifest.update({name: 301}), terminal.update({name: 301})))

    def test_margin_uses_slowest_clock_at_the_exact_case_cap(self):
        exact = self.checked(change_case=lambda row: row.update(wall_s=144, elapsed_s=144))
        slower = self.checked(change_case=lambda row: row.update(wall_s=144, elapsed_s=144.01))
        self.assertEqual(exact["guarded_case_s"], 180)
        self.assertTrue(exact["fits_unchanged_caps"])
        self.assertGreater(slower["guarded_case_s"], 180)
        self.assertFalse(slower["fits_unchanged_caps"])


if __name__ == "__main__":
    unittest.main()
