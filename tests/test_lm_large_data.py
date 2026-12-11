import hashlib
import tempfile
import unittest
from pathlib import Path

import lm_large_data as data


class LargeCorpusTests(unittest.TestCase):
    def test_byte_prefix_preserves_blank_rows_and_newlines(self):
        result, lines = data.encode(["", "é\n", "abc", "unused"], 4)
        self.assertEqual(result, b"\xc3\xa9\na")
        self.assertEqual(lines, ["", "é\n", "a"])
        with self.assertRaises(ValueError):
            data.encode(["é"], 3)

    def test_article_exclusion_boundaries(self):
        removed = []
        kept = list(data.clean_train(range(239067), removed))
        self.assertEqual(removed, list(range(239010, 239066)))
        self.assertEqual(kept[-2:], [239009, 239066])

    def test_overlap_checks_all_pairs(self):
        title = ["", " = Article = \n", ""]
        with self.assertRaisesRegex(ValueError, "train_test"):
            data.audit(title, [], [], title)
        with self.assertRaisesRegex(ValueError, "train_val"):
            data.audit(["a" * 128], [], ["a" * 128], [])
        with self.assertRaisesRegex(ValueError, "val_test"):
            data.audit([], [], title, title)
        report = data.audit(["a" * 127], [], ["a" * 127], [])
        self.assertEqual(report["train_val"]["max_shared_row_chars"], 127)

    def test_cache_is_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "source.parquet"
            path.write_bytes(b"original")
            expected = hashlib.sha256(b"original").hexdigest()
            self.assertEqual(data.fetch(path.parent, path.name, expected), path)
            path.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.fetch(path.parent, path.name, expected)
