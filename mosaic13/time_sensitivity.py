"""Dev-only interpolation diagnostics for the registered Mosaic13 matrix."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

CONTROLS = ("dense", "independent", "narrow", "tied")
KINDS = ("shared", *CONTROLS, "evo", "evo_random", "hier", "flat")
SEEDS = (17, 29, 43)


def curve(path):
    rows = list(map(json.loads, path.read_text(encoding="utf8").splitlines()))
    lr = {x["step"]: x["lr"] for x in rows if x["event"] == "train"}
    dev = [x for x in rows if x["event"] == "dev"]
    if [x["step"] for x in dev] != list(range(512, 4097, 512)):
        raise ValueError(path)
    points = []
    for x in dev:
        n = sum(d["n_tokens"] for d in x["docs"])
        loss = math.fsum(d["nll_sum"] for d in x["docs"]) / n
        if n != x["n_tokens"] or not math.isclose(math.exp(loss), x["ppl"]):
            raise ValueError(path)
        points.append((x["train_s"], loss, x["step"], lr[x["step"]]))
    if any(a[0] >= b[0] for a,b in zip(points,points[1:])):
        raise ValueError(path)
    return points


def linear(a,b,t):
    if not a[0] <= t <= b[0]:
        raise ValueError("outside observed times")
    return a[1] + (b[1]-a[1]) * (t-a[0]) / (b[0]-a[0])


def pct(x):
    return 100 * math.expm1(x)


def compare(shared, control):
    # Transform the slower model's loss to log(A/control) at fixed faster endpoint.
    slower, fast, sign = (shared, control, 1) if shared[-1][0] >= control[-1][0] else (control, shared, -1)
    t, fixed = fast[-1][:2]
    j = next(i for i,p in enumerate(slower) if p[0] >= t)
    if not j:
        raise ValueError("no preceding observation")
    a,b = slower[j-1:j+1]
    w = (t-a[0])/(b[0]-a[0])
    est = linear(a,b,t)
    # Second divided difference from one extra observed checkpoint.
    # Used only to assess curvature, never to replace the registered statistic.
    c = slower[j+1] if j+1 < len(slower) else slower[j-2]
    curvature = ((c[1]-b[1])/(c[0]-b[0]) - (b[1]-a[1])/(b[0]-a[0])) / (c[0]-a[0])
    quadratic = est + curvature*(t-a[0])*(t-b[0])
    left,right = [sign*(p[1]-fixed) for p in (a,b)]
    d = dict(quadratic=sign*(quadratic-fixed), linear=sign*(est-fixed), before=left, after=right,
             nearest=left if w < .5 else right, low=min(left,right), high=max(left,right),
             equal_tokens=shared[-1][1]-control[-1][1])
    info = dict(seconds=t, slower="shared" if sign==1 else "control",
                steps=[a[2],b[2]], width_s=b[0]-a[0], weight=w,
                lr=[a[3],b[3]], fast_lr=fast[-1][3],
                slower_ppl_change_pct=pct(b[1]-a[1]))
    return d, info


def analyze(root):
    curves = {(k,s):curve(root/f"{k}_{s}"/"metrics.jsonl") for k in KINDS for s in SEEDS}
    errors = {}
    for i in range(1,7):
        e = [pct(linear(c[i-1],c[i+1],c[i][0])-c[i][1]) for c in curves.values()]
        widths = [c[i+1][0]-c[i-1][0] for c in curves.values()]
        errors[(i+1)*512] = dict(median_abs=median(map(abs,e)), max_abs=max(map(abs,e)),
                                 mean_signed=mean(e), span_s=[min(widths),max(widths)])
    pairs = {}
    for k in CONTROLS:
        logs, details = [], {}
        for s in SEEDS:
            d, info = compare(curves["shared",s],curves[k,s])
            logs.append(d)
            details[s] = dict(**info, delta_pct={key:pct(v) for key,v in d.items()})
        pairs[k] = dict(delta_pct={key:pct(mean(d[key] for d in logs)) for key in logs[0]},
                        seeds=details)
    return dict(omitted_point_error_pct=errors, pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    print(json.dumps(analyze(p.parse_args().runs), indent=2, allow_nan=False))
