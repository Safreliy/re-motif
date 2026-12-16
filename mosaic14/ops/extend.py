"""Append-only job manifest builder. Run locally, then publish configs before jobs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "plans"
DATA = "D:/MosaicXIII/data"
FILE = ROOT / "jobs.json"
jobs = json.loads(FILE.read_text())


def load(name):
    return json.loads((ROOT / "cfg" / (name+".json")).read_text())


def add(name, args):
    if name in jobs and jobs[name] != args:
        raise ValueError(name)
    jobs[name] = args


def train(name, cfg):
    rel = "cfg/"+name+".json"
    path = ROOT / rel
    if path.exists() and load(name) != cfg:
        raise ValueError(name)
    path.write_text(json.dumps(cfg)+"\n")
    source = "src/wall_train.py" if cfg.get("wall_s") else "src/train.py"
    add(name,[source,"--config",rel,"--data",DATA,"--out","raw/"+name])


def save():
    FILE.write_text(json.dumps(jobs,indent=2)+"\n")


if __name__ == '__main__':
    add("b_probe_223",["src/b_probe.py","--ckpt","raw/b_pilot_223/last.pt",
        "--data",DATA,"--out","raw/b_probe_223.json","--docs","8"])
    add("profile_c_223",["src/profile_adaptive.py","--ckpt","raw/c_slow_223/last.pt",
        "--out","raw/profile_c_223.json"])
    for name in ["evo_causal","b_aligned_mixed","c_balanced"]:
        train(name+"_223",load(name+"_223"))
    for lr in [.0015,.003]:
        for name in ["a_layer_norm","c_slow","c_fixed","b_mixed","evo_loss",
                     "evo_gradient","evo_random","evo_unchanged"]:
            cfg=load(("b_pilot" if name=="b_mixed" else name)+"_223")
            train(f"{name}_197_{lr}",dict(cfg,lr=lr,seed=197,steps=4096,save=False,eval_every=1024))
    save()
