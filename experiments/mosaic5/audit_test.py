"""Only toy rows and public train partitions are used. No official test archives."""
import unittest
from pathlib import Path
import subprocess

from audit_release import partition, release
from audit_splits import manifest


class TestRelease(unittest.TestCase):
    def test_reject_before_freeze(self):
        with self.assertRaises((ValueError, subprocess.CalledProcessError)):
            release("ca5af7e6", [Path("absent1"), Path("absent2")])

    def test_balanced_toy(self):
        tasks = manifest()["tasks"]
        fine = list(range(100))*100
        inverse = {c: int(name[1:]) for name,t in tasks.items() if t["dataset"] == "c100"
                   for c in t["classes"]}
        coarse = [inverse[c] for c in fine]
        ids = partition(fine, coarse, tasks, "c100")
        self.assertEqual(len(ids), 8)
        self.assertEqual(ids["c12"][0], list(range(tasks["c12"]["classes"][0], 10000, 100)))
        coarse[ids["c12"][2][0]] = 9
        with self.assertRaises(ValueError):
            partition(fine, coarse, tasks, "c100")
        toy10 = list(range(10))*1000
        self.assertEqual(partition(toy10, None, tasks, "c10")["c10all"][1], list(range(1, 10000, 10)))
        toy10[1] = 0
        with self.assertRaises(ValueError):
            partition(toy10, None, tasks, "c10")


if __name__ == "__main__":
    unittest.main()
