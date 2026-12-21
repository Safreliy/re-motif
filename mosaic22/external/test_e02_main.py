"""E-02 plan, immutable binding and stratified recomputation on synthetic F-shaped data."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mosaic22.external.e02_main import (ARMS, DOMAINS, FAMILIES, LAYERS, build_plan, eval_ids,
                                         family_index, recalculate, tasks_for, validate_proof)
from mosaic22.model.runtime import token_sha


def fixture(path):
    records = []
    for i in range(FAMILIES):
        name = f"F{i + 1:02d}"
        ids = list(range(64 * i, 64 * (i + 1)))
        record = {"id": name, "domain": DOMAINS[i % 3], "source": f"fixture:{name}",
                  "source_sha256": hashlib.sha256(name.encode()).hexdigest(),
                  "character_offset": 0, "token_sha256": token_sha(ids)}
        data = json.dumps({**record, "ids": ids}, sort_keys=True).encode()
        (path / f"{name}.json").write_bytes(data)
        records.append({**record, "file_sha256": hashlib.sha256(data).hexdigest()})
    return records


class E02MainTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.records = fixture(self.directory)
        self.families = family_index(self.records)

    def test_exact_54_scheduled_no_eval_tokens_in_plan(self):
        sizing = json.loads(Path(__file__).with_name("e02-sizing-open.json").read_bytes())
        count = 0
        for layer in LAYERS:
            evidence = sizing["pilot_evidence_by_layer"][str(layer)]
            plan = build_plan(layer, self.families, sizing, "0" * 64, "E02-M-test", 14900000000, "1" * 64)
            self.assertEqual(plan["tasks"], tasks_for(layer, self.families, evidence["same_preparation"]))
            self.assertEqual(plan["prior"]["sha256"], evidence["terminal_sha256"])
            self.assertEqual(plan["preparation_sha256"], evidence["preparation_sha256"])
            self.assertEqual(plan["e02_layer"], layer)
            self.assertEqual((plan["startup_s"], plan["timeout_s"], plan["series_s"]), (300, 180, 7200))
            self.assertTrue(all(not row["open"] and "input_ids" not in row for row in plan["tasks"]))
            count += len(plan["tasks"])
        self.assertEqual(count, 54)

    def test_manifest_digest_order_and_lazy_case_file(self):
        self.assertEqual(eval_ids(self.directory, self.families["F01"]), list(range(64)))
        second = self.directory / "F02.json"
        second.unlink()
        self.assertEqual(eval_ids(self.directory, self.families["F01"]), list(range(64)))
        with self.assertRaises(FileNotFoundError):
            eval_ids(self.directory, self.families["F02"])
        a, b = self.records[:2]
        with self.assertRaisesRegex(ValueError, "order"):
            family_index([b, a, *self.records[2:]])
        with self.assertRaises((KeyError, ValueError)):
            validate_proof({"decision": "STOP", "stage": "M"})

    def test_bootstrap_retains_family_strata_and_marks_incomplete_layers(self):
        scope = {}
        for layer in LAYERS:
            effect = -(layer + 1) / 100
            scope[layer] = {case: {"scores": {arm: {"nll_sum": 189 + (effect * 63 if arm == "shared" else 0),
                                                    "tokens": 63, "elapsed_s": 1.0} for arm in ARMS},
                                   "nmse": {"shared": .1}} for case in self.families}
        complete = recalculate(self.families, scope)
        contrast = "shared_minus_q4_0_layer"
        self.assertAlmostEqual(complete["L20"]["contrasts"][contrast]["delta_nat_per_token"], -.21)
        joined = complete["equal_layer_average"]["contrasts"][contrast]
        for bound in joined["ci95"]:
            self.assertAlmostEqual(bound, -(.01 + .21 + .4) / 3)
        broken = deepcopy(scope)
        del broken[20]["F18"]
        partial = recalculate(self.families, broken)
        self.assertNotIn("equal_layer_average", partial)
        self.assertEqual(partial["L20"]["paired_families"], 17)
        self.assertIsNone(partial["L20"]["contrasts"][contrast]["ci95"])


if __name__ == "__main__":
    unittest.main()
