"""Replay compact V models from bank-scoped archives. No .pt or trainer imports.

Queue plan may provide plans=['t100m0', ...] using NAME.zip alongside NAME/
or plan='t100m0',archive='...zip'. The original .plan locks the test index.
"""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch
import codec
import data


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def replay(raw, archive, tasks, images, split="test"):
    start = time.time()
    models = []
    with zipfile.ZipFile(archive) as z:
        for row in json.loads(z.read("index.json")):
            m = row["meta"]
            task = tasks[m["task"]]
            assert m["split"] == split
            assert Path(row["raw"]).name == row["raw"] == m["id"]+".json"
            path = raw/row["raw"]
            assert json.loads(path.read_bytes()) == m
            n = path.with_suffix(".npz")
            assert sha(n.read_bytes()) == m["npz_sha"]
            with np.load(n) as npz:
                ids, y, ref, logits = (npz[k] for k in ("example_id","y","pred","logits"))
            groups = task["test" if split=="test" else "hold"]
            np.testing.assert_array_equal(ids, np.concatenate(groups))
            np.testing.assert_array_equal(y, np.repeat(np.arange(len(groups)),list(map(len,groups))))
            np.testing.assert_array_equal(ref, logits.argmax(1))
            data = images[task["dataset"]]
            parts = [z.read(row[k]+"."+k) for k in ("bank","task")]
            assert [sha(x) for x in parts] == [row["bank"],row["task"]]
            network = codec.decode(*parts).to(data.device)
            x = data[torch.as_tensor(ids,device=data.device)]
            result = torch.cat([network(chunk) for chunk in x.split(512)]).cpu().numpy()
            assert result.shape == logits.shape and np.isfinite(result).all()
            hard = result.argmax(1)
            err = np.flatnonzero(hard != ref)
            models.append(dict(raw=row["raw"], n=len(ids), correct=int((hard==y).sum()),
                max_abs=float(np.abs(result-logits).max()), changed=len(err),
                exact=sha(result.tobytes())==sha(logits.tobytes()),
                mismatch=[dict(id=int(ids[i]), truth=int(y[i]), replay=int(hard[i]), original=int(ref[i]),
                     gap=float(logits[i,ref[i]]-logits[i,hard[i]])) for i in err]))
            if len(models)%20 == 0:
                print(raw,len(models),round(time.time()-start,3),flush=True)
    assert models and len(models)==len({r["raw"] for r in models})
    return dict(torch=str(torch.__version__), cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), device=str(data.device),
        archive=sha(archive.read_bytes()), elapsed=time.time()-start,
        inputs=sum(r["n"] for r in models), changed=sum(r["changed"] for r in models),
        exact=sum(r["exact"] for r in models), batch=512, threads=torch.get_num_threads(), models=models)


def main(file):
    from telemetry_check import A100,A10
    cfg = json.loads(file.read_bytes())
    assert cfg["deterministic"] and not cfg["jobs"]
    configure()
    names = cfg.get("plans") or [cfg["plan"]]
    plans = {name:json.loads(Path(name+".plan").read_bytes()) for name in names}
    split = Path("splits.json").read_bytes()
    test = Path("test.json").read_bytes()
    for plan in plans.values():
        assert plan["deterministic"] and plan["freeze_commit"]
        assert plan["test_sha256"] == sha(test) and plan["splits"] == sha(split)
        assert all(j["split"]=="test" for j in plan["jobs"])
    tasks = json.loads(split)["tasks"]
    for key, rows in json.loads(test).items():
        tasks[key]["test"] = rows
    root = Path(file.stem)
    root.mkdir(exist_ok=True)
    env = dict(device=torch.cuda.get_device_name(), cublas=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        tf32=[torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32],
        deterministic=torch.are_deterministic_algorithms_enabled(),
        files={path.name:sha(path.read_bytes()) for path in Path(".").glob("*.py")})
    images = {key:torch.as_tensor(data.read(src,key)[0]["test"],device="cuda")
                 .float().sub_(127.5).div_(127.5) for key,src in (("c100",A100),("c10",A10))}
    for name,plan in plans.items():
        archive = Path(cfg.get("archive",name+".zip"))
        out = replay(Path(name),archive,tasks,images)
        assert {r["raw"] for r in out["models"]} == {j["id"]+".json" for j in plan["jobs"]}
        temp = root/(name+".tmp")
        temp.write_bytes((json.dumps(dict(out,env=env),indent=2)+"\n").encode())
        temp.replace(root/(name+".json"))
        print(name,"predictions",out["inputs"],"changes",out["changed"],"exact models",out["exact"],flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
