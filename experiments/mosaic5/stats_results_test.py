"""Synthetic coverage, pairing, outcome and permutation checks. No evaluation files."""
from hashlib import sha256
from itertools import product
import unittest

import numpy as np

from stats_results import EXACT, MAIN, summarize, verify_schedule


def toy(tasks, repeats):
    n = 10000 if tasks == ("c10all",) else 500
    cells = {}
    for m in MAIN.values():
        cells[m] = rows = {}
        for t,b,r in product(tasks, range(5), range(repeats)):
            job = dict(task=t, support=r, bank=b, k=100, split="confirm", n=n,
                       head_sha="a"*64, sampled_sha="b"*64, aug_sha="c"*64, aug=True)
            hit = np.arange(n) < n*(52 if m=="spatial_growth" else 50)//100
            rows[t,b,r] = dict(job=job, hit=hit, pred=(~hit).astype(int))
    return cells


class CheckResults(unittest.TestCase):
    def test_pair(self):
        tasks = ("c10","c11")
        cells = toy(tasks, 3)
        out = summarize(cells, tasks, 100, confirm=True)
        effect = out["effects"]["growth_spatial"]
        self.assertEqual([effect[k] for k in ("mean","wins","losses","changed","n")],
                         [2.,300,0,300,15000])
        self.assertEqual(effect["ci_adjusted"], [2.,2.])
        rows = cells["spatial_static"]
        key = ("c11",4,2)
        rows[key]["job"]["sampled_sha"] = "x"*64
        with self.assertRaisesRegex(ValueError, "sampled_sha"):
            summarize(cells, tasks, 100)
        rows.pop(key)
        with self.assertRaisesRegex(ValueError, "cells"):
            summarize(cells, tasks, 100)

    def test_full(self):
        for tasks,k in [(EXACT,500), (("c10all",),0)]:
            out = summarize(toy(tasks, 1), tasks, k)
            self.assertEqual(out["effects"]["interaction"]["cells"],5*len(tasks))
            self.assertEqual(out["effects"]["interaction"]["mean"],2.)

    def test_schedule(self):
        ids = np.arange(100, 297)
        def verify(local):
            scheduled = ids[local]
            row = dict(sampled_id_sha=sha256(scheduled.tobytes()).hexdigest(),
                       sampled_sha=sha256(local.tobytes()).hexdigest(),
                       steps=2, n_unique=197, complete_passes=1)
            verify_schedule(ids, scheduled, row)
        values = (np.arange(256)%197).reshape(2,128)
        verify(values)
        for index in (1,230):
            invalid = values.copy()
            invalid.flat[index] = 0
            with self.assertRaisesRegex(ValueError, "replacement"):
                verify(invalid)


if __name__ == "__main__":
    unittest.main()
