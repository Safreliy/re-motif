"""Prepare real RGB examples and model payloads for a standalone offline reader."""
from base64 import b64encode
from pathlib import Path
import json
import tarfile
import numpy as np
import export
import replay

TASK_NAMES = [
    "Водные млекопитающие", "Рыбы", "Цветы", "Посуда", "Фрукты и овощи",
    "Электроприборы", "Мебель", "Насекомые", "Крупные хищники", "Постройки",
    "Природные ландшафты", "Крупные травоядные", "Млекопитающие", "Беспозвоночные",
    "Люди", "Рептилии", "Мелкие млекопитающие", "Деревья", "Транспорт I",
    "Транспорт II", "Все 10 классов",
]


def labels(archive, key):
    target = "fine_label_names.txt" if key == "c100" else "batches.meta.txt"
    with tarfile.open(archive,"r|gz") as src:
        for obj in src:
            if Path(obj.name).name == target:
                return src.extractfile(obj).read().decode().strip().splitlines()
    raise ValueError(target)


def task_name(task):
    return TASK_NAMES[20 if task == "c10all" else int(task[1:])]


def example_ids(labels, predictions, n=3):
    """First correct and first incorrect cases, preferring distinct true classes."""
    selected = []
    for ok in (True, False):
        seen = set()
        choices = []
        candidates = np.flatnonzero((labels == predictions) == ok)
        for i in candidates:
            if labels[i] not in seen:
                choices.append(i)
                seen.add(labels[i])
        choices.extend(i for i in candidates if i not in choices[:n])
        selected.extend(choices[:n])
    return selected


def examples(model, images, groups, ref):
    ids = np.concatenate(groups).astype(int)
    truth = np.repeat(np.arange(len(groups)),list(map(len,groups)))
    selected = example_ids(truth,np.asarray(ref))
    x = images[ids[selected]]
    _, scores = replay.infer(model,x)
    gray = np.repeat(np.rint(x.mean(axis=1,keepdims=True)).astype("u1"),3,axis=1)
    _, gray_scores = replay.infer(model,gray)
    _, bgr_scores = replay.infer(model,x[:,::-1])
    return [dict(index=int(ids[i]),rgb=b64encode(x[j].tobytes()).decode(),
                 truth=int(truth[i]),gpu=int(ref[i]),scores=scores[j].tolist(),
                 gray=gray_scores[j].tolist(),bgr=bgr_scores[j].tolist())
            for j,i in enumerate(selected)]


def payload(model_dir, raw, task_specs, groups, images, names, method="free_grow"):
    """One library and all available first-seed K100 maps across tasks."""
    detail = {}
    model_dir = Path(model_dir)
    for line in (model_dir/"replay.jsonl").read_text().splitlines():
        r = json.loads(line)
        if (r["method"],r["seed"],r["support"],r["k"]) == (method,0,0,100):
            detail[r["task"]] = r
    atlas = dict(libraries={},maps={}, method=method)
    for task_id,r in sorted(detail.items(), key=lambda item:(item[0]=="c10all",item[0])):
        spec = task_specs[task_id]
        domain = spec["dataset"]
        model = export.decode(*export.read_pair(model_dir,r["paths"]))
        digest = r["shared_sha"]
        atlas["libraries"][digest] = dict(lib=model["lib"],w=model["w"].tolist())
        reference = raw[(method,task_id,100,0,0)]["pred"]
        assert spec["classes"] == model["classes"]
        atlas["maps"][task_id] = dict(name=task_name(task_id), dataset=domain,
            classes=[names[domain][i].replace("_"," ") for i in spec["classes"]],
            ids=spec["classes"], library=digest, sha=r["task_sha"],
            graph=model["map"], head=model["head"].tolist(),info=r["info"],
            examples=examples(model,images[domain],groups[task_id],reference))
    return atlas
