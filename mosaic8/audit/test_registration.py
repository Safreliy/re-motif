from copy import deepcopy
import unittest

from mosaic8.audit.registration import inspect, object_sha


class TestRegistration(unittest.TestCase):
    def setUp(self):
        method = dict(id="a", inputs=["test"], domains=["pg"], comparison="BGE", sha256={"test": "a"})
        f = self.frozen = dict(
            files=dict(test="a", known="f"), variants=[method],
            base_files={"pytorch_model.bin": "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"},
            metric_protocol=dict(primary="nDCG@10", secondary="Recall@50", query_tokens=96, document_tokens=256,
                                 pg_reduce="max per page", encoder="FP16 SDPA / CLS float32 L2"),
            sections={"example": {"budget": 1}}, created_utc="2026-01-01T00:00:00Z")
        self.refs = dict(data={"test": "a"}, indexes={}, b3={}, matched={"missing": "d"},
                         plans={"example": dict(file="f", section=object_sha(f["sections"]["example"]),
                                                variants={"a": object_sha(method)})})

    def test_preview_is_incomplete(self):
        self.assertEqual(inspect(self.frozen, self.refs, preview=True)["absent"], ["missing"])
        with self.assertRaises(ValueError):
            inspect(self.frozen, self.refs)

    def test_changed_input(self):
        for path in ("data/pg/test.labeled.jsonl", "test", "known"):
            d = deepcopy(self.frozen)
            d["files"][path] = "new"
            with self.assertRaises(ValueError):
                inspect(d, self.refs, preview=True)

    def test_selection_change(self):
        for target in ("variant", "metric", "section"):
            d = deepcopy(self.frozen)
            if target == "variant":
                d["variants"][0]["comparison"] = "Other"
            elif target == "metric":
                d["metric_protocol"]["query_tokens"] = 512
            else:
                d["sections"]["example"]["budget"] = 2
            with self.assertRaises(ValueError):
                inspect(d, self.refs, preview=True)
