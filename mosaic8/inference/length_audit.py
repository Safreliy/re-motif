"""Seed 17, isolate augmentation in KD versus recalibration + KD."""
import gzip
import json
from pathlib import Path
if __package__:
    from .compare import read, ranks, paired_metrics
else:
    from compare import read, ranks, paired_metrics


def audit(root):
    name = "adaptivekd-43.75"
    sources = [("d10", "bias"), ("d15kd", name), ("d15both", name)]
    cfg = [read(root/r/"config.json") for r, _ in sources]
    if cfg[1]["mixed_sha256"] != cfg[2]["mixed_sha256"]:
        raise ValueError("Different augmented train input")
    original = read(root/"d8b/s17.L48/config.json")
    if original["fit_sha256"] != cfg[1]["fit_sha256"] or cfg[1]["fit_sha256"] != cfg[2]["fit_sha256"]:
        raise ValueError("Different short train input")
    masks = []
    for run in ["d8b/s17.L48", "d15kd", "d15both"]:
        with gzip.open(root/run/(name+".mask.json.gz")) as f:
            masks.append({(r["layer"], i) for r in json.load(f)["layers"] for i in r["removed"]})
    if masks[0] != masks[1] or len(masks[0]) != len(masks[2]):
        raise ValueError("Unpaired deletion budgets")
    rows = [read(root/r/(k+".json")) for r,k in sources]
    if rows[0]["recipe"]["sha256"] != read(root/"d8b/s17.L48"/(name+".json"))["recipe"]["sha256"]:
        raise ValueError("Unexpected D10 mask")
    out = {"channels_removed": len(masks[0]), "changed_deletions": len(masks[0]-masks[2])}
    for i,j in ((0,1),(1,2),(0,2)):
        metrics = {}
        for split in rows[i]["fixed"]:
            a,b = [rows[t]["fixed"][split] for t in (i,j)]
            if any(a[k]!=b[k] for k in ("index_sha256","docs_sha256","queries_sha256")):
                raise ValueError("Unpaired dev data")
            metrics[split] = [tuple(ranks(root/sources[t][0],sources[t][1],split,rows[t]["fixed"][split])
                                    for t in (i,j))]
        out[sources[j][0]+"_minus_"+sources[i][0]] = paired_metrics(metrics, 1)
    return out


if __name__ == "__main__":
    root = Path(__file__).parent/"results"
    (root/"length-audit.json").write_text(json.dumps(audit(root), indent=2)+"\n", encoding="utf8")
