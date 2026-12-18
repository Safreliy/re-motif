"""Check bank identity and document sensitivity of the locked first build."""
import csv
import json
import math
import sys
from pathlib import Path


def compare(rows, base):
    def growth(sample):
        n = sum(r["bank40"]["targets"] for r in sample)
        delta = sum(r["bank40"]["nll"] - r[base]["nll"] for r in sample)
        return 100 * math.expm1(delta / n)

    metrics = [r["metrics"] for r in rows]
    assert all(r[base]["targets"] == r["bank40"]["targets"] > 0 for r in metrics)
    loo = [growth(metrics[:i] + metrics[i+1:]) for i in range(len(metrics))]
    return [base, len(rows), growth(metrics), min(loo), max(loo),
            sum(growth([r]) > 0 for r in metrics)]


def main(root):
    run = json.loads((root / "network_full176.json").read_text())
    with Path(__file__).with_name("primary.csv").open() as f:
        expected = {"runs/bank/" + r["name"] + ".pt": r["sha256"] for r in csv.DictReader(f)}
    assert len(expected) == 40 and expected == run["sha256"]
    assert all(run["configs"]["bank40"][str(i)].endswith(f"/L{i:02}_K176_S2_R0_all_q4x131.pt")
               for i in range(40))
    tech = sorted(run["rows"], key=lambda r: r["id"])
    prose = run["prose"]["rows"]
    assert [r["id"] for r in tech] == list(range(300000, 300017)) and len(prose) == 4
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["split", "reference", "docs", "ppl_growth_pct", "loo_min_pct",
                     "loo_max_pct", "docs_higher_ppl"])
    for split, rows in [("pilot", tech[:4]), ("remaining", tech[4:]),
                        ("technical", tech), ("prose", prose)]:
        for base in ("teacher", "mixed40"):
            writer.writerow([split, *compare(rows, base)])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
