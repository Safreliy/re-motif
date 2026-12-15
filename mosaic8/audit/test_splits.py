import unittest

from mosaic8.audit.splits import compare_splits


class TestSplits(unittest.TestCase):
    def test_pg_conflicts(self):
        one = dict(id="1", text="Ещё?", pos=["a"], neg=["b"], lang="ru", family="f")
        other = dict(one, id="2", text="ЕЩЕ !")
        result = compare_splits("pg", {"train": [one], "dev": [other]}, {"a", "b"})
        self.assertEqual({p[2] for p in result["problems"]}, {"pos", "family", "text"})

    def test_fiqa_positive_pages_may_repeat(self):
        one = dict(id="1", text="Where?", pos=["a"], neg=[], lang="en", family="1")
        other = dict(one, id="2", family="2", text="When?")
        result = compare_splits("fiqa", {"train": [one], "dev": [other]}, {"a"})
        self.assertFalse(result["problems"])
        self.assertEqual(result["notes"], [["train", "dev", "pos", 1, ["a"]]])
