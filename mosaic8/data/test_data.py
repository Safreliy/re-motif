from pathlib import Path
import json
import tempfile
import unittest

from mosaic8.data.prepare import chunks, rows, digest
from mosaic8.data.pgset import HERE, manual
from mosaic8.data.manifest import blind
from mosaic8.data.unlock import validate_lock, join, PROTOCOL


class DataTest(unittest.TestCase):
    def test_header_and_overlap(self):
        words = " ".join(str(i) for i in range(130))
        html = ('<title>Demo</title><div class="navheader">ignore</div><h1>Demo</h1>'
                '<p>Head &amp; tail</p><h2>Part</h2><p>'+words+'</p><div class="navfooter">ignore</div>')
        a,b,c = list(chunks("demo.html",html))
        self.assertEqual(a["text"],"Demo\nHead & tail")
        self.assertTrue(b["text"].endswith("123 124"))
        self.assertTrue(c["text"].startswith("Demo | Part\n110 111"))
        self.assertEqual(c["id"],"demo.html#2")
        self.assertNotIn("ignore",c["text"])

    def test_blind(self):
        with tempfile.TemporaryDirectory() as d:
            blind(Path(d))
            qs = list(rows(Path(d)/"test.jsonl"))
            self.assertEqual(len(qs),154)
            self.assertEqual(len({q["family"] for q in qs}),24)
            self.assertEqual(len({q["question_id"] for q in qs}),77)
            self.assertFalse(any("pos" in q or "neg" in q for q in qs))
            for a,b in zip(qs[::2],qs[1::2]):
                self.assertEqual((a["lang"],b["lang"]),("en","ru"))
                self.assertEqual(a["family"],b["family"])
                self.assertEqual(a["question_id"],b["question_id"])

    def test_split_sources(self):
        qs = list(manual("dev"))
        self.assertEqual(len(qs),64)
        self.assertEqual(len(set(q["family"] for q in qs)),16)
        d = list(rows(HERE/"dba_train.jsonl"))+list(rows(HERE/"dba_test.jsonl"))
        self.assertEqual(len({x["qid"] for x in d}),len(d))
        self.assertTrue(all(x["license"].startswith("CC BY-SA") and x["author"] for x in d))

    def test_lock_and_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sample = root/"file"
            sample.write_bytes(b"original")
            path = root/"demo.json"
            lock = dict(created_utc="test",variants=["x"],protocol_sha256=PROTOCOL,files={"file":digest(sample)})
            path.write_text(json.dumps(lock))
            self.assertEqual(validate_lock(path,digest(path),root),lock)
            with self.assertRaises(ValueError):
                validate_lock(path,"wrong",root)
            sample.write_bytes(b"new")
            with self.assertRaises(ValueError):
                validate_lock(path,digest(path),root)

    def test_join_keeps_order(self):
        qs = [{"id":"1"},{"id":"2"}]
        merged = join(qs,{"2":["b"],"1":["a"]},{"a","b"},set())
        self.assertEqual([q["pos"] for q in merged],[["a"],["b"]])
        with self.assertRaises(ValueError):
            join(qs,{"1":["a"]},{"a","b"},set())
        with self.assertRaises(ValueError):
            join(qs,{"1":["a"],"2":["b"]},{"a","b"},{"b"})
