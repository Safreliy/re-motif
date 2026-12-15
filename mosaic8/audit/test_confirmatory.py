import json
from pathlib import Path
import tempfile
import unittest

from mosaic8.audit.confirmatory import Cohort, threshold, lock_record, PROTOCOL_HASH, ADDENDUM_HASH
from mosaic8.audit.paired import digest


class TestConfirmatory(unittest.TestCase):
    def test_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lock.json"
            lock = dict(protocol_sha256=PROTOCOL_HASH, addendum_sha256=ADDENDUM_HASH, created_utc="2026-12-14T10:05:00+00:00",
                        model_revision="5617a9f61b028005a4858fdac845db406aefb181",
                        base_files={"weights": "1" * 64},
                        variants=[dict(id="a", inputs=["a"])], files={"a": "0" * 64, "ADDENDUM.md": ADDENDUM_HASH,
                                                                          "PROTOCOL.md": PROTOCOL_HASH})
            path.write_text(json.dumps(lock))
            expected = digest(path)
            self.assertEqual(lock_record(path, expected), lock)
            for change in (dict(base_files={}), dict(addendum_sha256="0" * 64),
                           dict(variants=[dict(id="m", inputs=["missing"])]),
                           dict(variants=2 * lock["variants"])):
                path.write_text(json.dumps({**lock, **change}))
                with self.assertRaises(ValueError):
                    lock_record(path, digest(path))
            path.write_text(json.dumps({**lock, "variants": ["b"]}))
            with self.assertRaises(ValueError):
                lock_record(path, expected)

    def test_gate(self):
        positive = {"ndcg10": {"ci95": [.001, .006]}}
        equal = {"ndcg10": {"delta": -.01}}
        self.assertTrue(threshold(positive, equal, equal, 25, 100)["passed"])
        self.assertFalse(threshold(positive, equal, equal, 26, 100)["passed"])
        positive["ndcg10"]["ci95"][0] = 0
        self.assertFalse(threshold(positive, equal, equal, 25, 100)["passed"])

    def test_ranks(self):
        docs = list(map(str, range(51)))
        questions = {q: dict(pos=["0"], family="one", lang=q) for q in ("ru", "en")}
        cohort = Cohort("pg", questions, docs)
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / f"{i}.jsonl" for i in range(3)]
            for i, path in enumerate(paths):
                path.write_text("".join(json.dumps({"id": q, "ranked": docs[i:i+50] if i < 2 else docs[:50]})
                                        + "\n" for q in questions))
            cohort.add("base", {"0": paths[1]}, "fixed")
            cohort.add("trained", {"1": paths[0], "2": paths[2]}, "fixed")
            cohort.add("other", {"1": paths[2], "3": paths[0]}, "fixed")
            cohort.add("rebuild", {"0": paths[0]}, "rebuilt")
            with self.assertRaises(ValueError):
                cohort.diff("other", "trained")
            with self.assertRaises(ValueError):
                cohort.diff("rebuild", "base")
            with self.assertRaises(ValueError):
                cohort.add("bad", {"1": paths[1]}, "fixed", {"1": "not the hash"})
            result = cohort.diff("trained", "base")
            self.assertEqual(result["clusters"], 1)
            self.assertEqual(result["recall50"]["delta"], 1.)
            self.assertEqual(result["ndcg10"]["ci95"], [1., 1.])
            cases = cohort.export()["comparisons"]["trained vs base"]["examples"]
            self.assertEqual(cases[0]["control"]["0"], ("1", None))
