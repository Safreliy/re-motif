"""A15/A17: compare lattices after checking source and adaptation stochastic inputs."""
import json
from pathlib import Path
import sys

from audit_grid import BRANCHES, KEYS, load_grid, pair_summary, paired, require


def mac(width, pyramid, classes=5):
    positions = 2*16*16+4*8*8 if pyramid else 6*8*8
    return 3072*width + 9*width**2*positions + 4*classes*width


def audit(root):
    sources = {}
    for bank in range(3):
        files = [root/"a15"/f"s_{m}{bank}.json" for m in BRANCHES]
        files += [root/"a17"/f"s_{m}{w}_{bank}.json" for w in (64, 48) for m in BRANCHES]
        jobs = [json.loads(p.read_bytes()) for p in files]
        for j in jobs:
            require(j["bank"] == bank and j["steps"] == 600 and j["grow"] == [200, 400], "schedule")
            require(j["aug"] and j["spatial"], "flags")
        for field in ("sampled_sha", "aug_sha"):
            require(len({j[field] for j in jobs}) == 1 and len(jobs[0][field]) == 64, (field, bank))
        for same_width in (jobs[:4], jobs[4:]):
            require(len({j["head_sha"] for j in same_width}) == 1, "source initial head")
        sources[bank] = {f:jobs[0][f] for f in ("sampled_sha", "aug_sha")}
    a = load_grid(root, "a15", BRANCHES)
    b = load_grid(root, "a17", [m+width for width in ("64", "48") for m in BRANCHES])
    for key in KEYS:
        paired(*(a[m][key] for m in BRANCHES), *(b[m+"64"][key] for m in BRANCHES))
        paired(*(v[key] for v in b.values()), head=False)
    anchor = pair_summary(a, *BRANCHES)
    out = dict(source_digests=sources, baseline=anchor, mac=mac(64,False))
    for w in (64, 48):
        summary = pair_summary(b, "static"+str(w), "frequency"+str(w))
        out[str(w)] = dict(scores=summary, improvement=summary["mean"]-anchor["mean"],
                           mac=mac(w,True), mac_ratio=mac(w,True)/out["mac"])
    out["criterion"] = out["64"]["improvement"] >= 1 and out["48"]["improvement"] > 0
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, allow_nan=False))
