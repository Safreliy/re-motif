"""Paired dev bootstrap. Excludes long runs and sealed results."""
import argparse
import json
from pathlib import Path
import numpy as np


def load(root,name):
    path = root / ("p_c_"+name)
    result = json.loads((path/"result.json").read_text())
    args = json.loads((path/"args.json").read_text())
    expected = dict(batch=16,context=512,steps=1024,seed=170701,lr=0.00075,
                    variant="tying:c_"+name)
    if not expected.items() <= args.items() or result["step"]!=1024 or result["tokens"]!=8388608:
        raise ValueError(path)
    docs = result["dev"]["docs"]
    tokens = np.array([d["tokens"] for d in docs])
    losses = np.array([d["nll_sum"] for d in docs])
    if len(docs)!=60 or tokens.sum()!=321863 or not np.isclose(
            np.exp(losses.sum()/tokens.sum()),result["dev"]["ppl"],rtol=1e-12,atol=0):
        raise ValueError(path)
    identity = (result["files"],[(d["doc_id"],d["tokens"]) for d in docs])
    return identity,tokens,losses


def compare(root,names):
    base,n,x = load(root,names[0])
    idx = np.random.default_rng(170701).integers(0,len(n),size=(10000,len(n)))
    print("arm,ppl,vs,delta_pct,lo95,hi95")
    for name in names:
        other,_,y = load(root,name)
        if base!=other:
            raise ValueError(name)
        boot = 100*np.expm1((y-x)[idx].sum(1)/n[idx].sum(1))
        print(name,np.exp(y.sum()/n.sum()),names[0],100*np.expm1((y-x).sum()/n.sum()),
              *np.quantile(boot,[.025,.975]),sep=",")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("names",nargs="+")
    args = parser.parse_args()
    compare(args.root,args.names)
