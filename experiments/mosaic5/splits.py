"""Generate public train indices and pixel-only audit, excluding all test matches."""
import hashlib
import json
import itertools
import sys
import numpy as np
import data


def digest(x):
    return hashlib.sha256(x).hexdigest()


def order(pool, salt):
    return sorted(pool, key=lambda i: digest(f"IV/{salt}/{i}".encode()))


def make(paths):
    pixels, labels, audit = {}, {}, {}
    for name, path in zip(data.SHA, paths):
        xs, labels[name] = data.read(path, name)
        for split, x in xs.items():
            key = name + "/" + split
            pixels[key] = [digest(row) for row in x]
            audit[key] = dict(shape=x.shape, sha256=digest(x), unique=len(set(pixels[key])),
                              mean=x.mean(axis=(0,2,3)).tolist())
    sets = {key:set(v) for key,v in pixels.items()}
    audit["intersection_unique"] = {a+" "+b:len(sets[a]&sets[b]) for a,b in itertools.combinations(sets,2)}
    seen = sets["c100/test"] | sets["c10/test"]
    tasks = {}
    for name, y in labels.items():
        assert (np.bincount(y[:, -1]) == 50000 // int(name[1:])).all()
        allowed = []
        for i, h in enumerate(pixels[name+"/train"]):
            if h not in seen:
                allowed.append(i)
                seen.add(h)
        audit[name+"/train"]["excluded"] = len(y)-len(allowed)
        by_class = [[] for _ in range(int(name[1:]))]
        for i in allowed:
            by_class[y[i,-1]].append(i)
        for g in (range(20) if name=="c100" else [20]):
            task = f"c{g:02d}" if g<20 else "c10all"
            classes = sorted(map(int, np.unique(y[y[:,0]==g,1]))) if g<20 else list(range(10))
            assert len(classes)==(5 if g<20 else 10)
            split, n = ("source",50) if g<10 else ("validation",250) if g<12 else ("target",0)
            pools = [order(by_class[c],task) for c in classes]
            hold, fit = [p[:n] for p in pools], [p[n:] for p in pools]
            assert min(map(len,fit))>=100
            support = {str(r):[order(p,f"{task}/{r}")[:500] for p in fit] for r in range(3)}
            tasks[task] = dict(dataset=name,split=split,classes=classes,fit=fit,hold=hold,support=support)
            if split == "validation":
                tasks[task]["hold"] = [row[:150] for row in hold]
                tasks[task]["confirm"] = [row[150:] for row in hold]
    return dict(sha256=data.SHA,tasks=tasks,audit=audit)


if __name__=="__main__":
    path100,path10 = sys.argv[1:]
    print(json.dumps(make([path100,path10]),sort_keys=True,separators=(",",":")))
