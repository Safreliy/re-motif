"""Use the existing self-contained IV export for IV DAG, CNN and Q4 controls."""
from pathlib import Path
import sys
import torch

# Package-relative imports avoid mixing the two generations' codec.py files.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.mosaic4 import export, replay


def legacy(method):
    return method.startswith("iv_") or method in ("linear_q4","cnn","cnn_aug")


def encode(pt,meta,classes):
    state=torch.load(pt,map_location="cpu",weights_only=True)
    bank,task=export.encode(state.get("state",state),meta["method"],classes)
    model=export.decode(bank,task)
    _,info=replay.prepare(model)
    b,t=8*len(bank),8*len(task)
    if model["kind"]=="cnn":
        head=32*385*len(classes)
    elif model["kind"]=="linear_q4":
        head=4*3072*len(classes)+64*len(classes)
    else:
        head=32*model["head"].size
    cost=dict(bank=b,task=t,head=head,mac=int(info["mac"]),format="NM4",
              total={str(n):t+b/n for n in (1,16,100)})
    return bank,task,cost


def apply(bank,task,x,batch):
    return replay.infer(export.decode(bank,task),x,batch=batch)[1]
