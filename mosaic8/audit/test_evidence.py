"""Offline checks of the publication and independent statistical procedures."""
from html.parser import HTMLParser
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mosaic8.audit import report
from mosaic8.audit.interaction import compare_maps
from mosaic8.audit.telemetry import integrate, series


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.targets = set()
        self.resources = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        href = attrs.get("href", "")
        if href.startswith("#"):
            self.targets.add(href[1:])
        elif href and tag != "a":
            self.resources.add(href)
        for key in ("src", "srcset", "poster", "data-src"):
            if key in attrs and not attrs[key].startswith("data:"):
                self.resources.add(attrs[key])


class TestEvidence(unittest.TestCase):
    def test_power(self):
        with TemporaryDirectory() as tmp:
            csv = Path(tmp) / "power.csv"
            sample = "1970/01/01 03:00:0{}.000,50,{},{}\n"
            csv.write_text("".join(sample.format(t, 100 + t, 20 + 2*t) for t in [0, 4, 8]))
            data = series(csv, 3)
            result = integrate(data, 2, 6)
            self.assertEqual(result["peak_mib"], 104)
            self.assertEqual(result["joules"], 112)
            self.assertEqual(result["watts"], 28)
            self.assertEqual(result["max_gap"], 2)
            with self.assertRaises(ValueError):
                integrate(data, -1, 6)
            csv.write_text(csv.read_text() + sample.format(8, 10, 10))
            with self.assertRaises(ValueError):
                series(csv, 3)

    def test_english_interaction(self):
        labels = {"pg": {"1": dict(lang="ru", family="x"), "2": dict(lang="en", family="x")},
                  "fiqa": {"3": {}}}
        scores = {"pg": {"pg": np.array([[[1.,0.],[.75,.5]]]), "fiqa": np.array([[[0.,1.],[.5,.5]]])},
                  "fiqa": {"pg": np.array([[[.25,.5]]]), "fiqa": np.array([[[.75,.25]]])}}
        result = compare_maps(labels, scores)
        self.assertEqual(result["ndcg10"]["ci95"], [.75, .75])
        self.assertEqual(result["recall50"]["interaction"], -.25)
        scores["pg"]["pg"] = np.repeat(scores["pg"]["pg"], 2, axis=0)
        with self.assertRaises(ValueError):
            compare_maps(labels, scores)

    def test_report(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.html"
            with patch("sys.argv", ["report.py", "--out", str(path)]):
                report.main()
            html = path.read_text(encoding="utf-8")
        canonical = Path(report.__file__).resolve().parents[2] / "REPORT-MOSAIC-8-BGE-M3.html"
        self.assertTrue(html == canonical.read_text(encoding="utf-8"), "Regenerate standalone HTML")
        parser = Page()
        parser.feed(html)
        parser.close()
        self.assertFalse(parser.resources)
        self.assertFalse(parser.targets.difference(parser.ids))
        self.assertEqual(len(set(parser.ids)), len(parser.ids))
        self.assertGreaterEqual(len(parser.targets), 5)
        self.assertNotRegex(html, re.compile(r"@import\s+|url\(\s*['\"]?(?:https?:)?//", re.I))
