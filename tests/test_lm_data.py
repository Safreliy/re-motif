"""Offline tests. Set WIKITEXT_PARQUET_DIR to also verify the pinned corpus."""
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from lm_data import SOURCES, load_rows, prepare


class WikiTextTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.rows = {
            key: ["", f" = {key} = \n", "", " Zürich \n", " = table = \n", " tail"]
            for key in SOURCES
        }

    def test_bytes_and_manifest(self):
        metadata = prepare(self.out, self.rows)
        self.assertEqual(json.loads((self.out / "metadata.json").read_text()), metadata)
        for key, rows in self.rows.items():
            raw = (self.out / f"{key}.bin").read_bytes()
            self.assertEqual(raw.decode("utf-8"), "".join(rows))
            split = metadata["splits"][key]
            self.assertEqual(split["distinct_title_lines"], 1)
            self.assertEqual(split["sha256"], sha256(raw).hexdigest())
            self.assertEqual(split["tokens"], len(raw))
        self.assertEqual(metadata["splits"]["val"]["source_split"], "validation")

    def test_title_leak(self):
        self.rows["test"][1] = self.rows["train"][1]
        with self.assertRaisesRegex(ValueError, "titles"):
            prepare(self.out, self.rows)
        self.assertFalse((self.out / "train.bin").exists())

    def test_paragraph_leak(self):
        for key in ("val", "test"):
            self.rows[key].append("long repeated paragraph " * 10)
        with self.assertRaisesRegex(ValueError, "long row"):
            prepare(self.out, self.rows)

    @unittest.skipUnless(os.getenv("WIKITEXT_PARQUET_DIR"), "requires WikiText parquet")
    def test_real_corpus(self):
        directory = Path(os.environ["WIKITEXT_PARQUET_DIR"])
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_rows("test", "0" * 64, directory)
        rows = {k: load_rows(s, digest, directory) for k, (s, digest) in SOURCES.items()}
        splits = prepare(self.out, rows)["splits"]
        for key, size, articles, digest in [
            ("train", 10914845, 600, "fc1dd2874bf42e945db9bd38e856ae18010f5c088e7446c706c5ba2f39310ee3"),
            ("val", 1144248, 60, "8ef749789ca0693435d20b3f81d5638c19edcebc5a68586dcf09bdf47ef9542f"),
            ("test", 1287656, 60, "bbf94c53a05abe9ee670d3b6343608095822c85e26de37c70b24fc571964574a"),
        ]:
            self.assertEqual(splits[key]["tokens"], size)
            self.assertEqual(splits[key]["distinct_title_lines"], articles)
            self.assertEqual(splits[key]["sha256"], digest)
