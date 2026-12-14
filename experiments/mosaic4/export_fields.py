"""Exact additive accounting of uncompressed NM4 field sizes on archived models."""
import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import json
import zlib

import codec


GROUPS=dict(input="input",kind="input",map="map",head="head",lib="types",w="weights",
            library="reference",classes="classes",weights="weights",q4="weights",
            scale="weights",bias="weights")


def breakdown(blob):
    state=codec.unpack(blob)
    result=defaultdict(int)
    result["framing"]=len(codec.MAGIC)+1+len(list(codec._uint(len(state))))
    for k,v in state.items():
        buf=bytearray()
        codec._put(buf,k)
        codec._put(buf,v)
        result[GROUPS[k]]+=len(buf)
    if sum(result.values())!=len(codec.MAGIC)+len(zlib.decompress(blob[4:])):
        raise ValueError("Non-additive representation")
    return dict(result)


def collect(folder):
    cache={}
    groups=defaultdict(list)
    with ZipFile(folder/"models.zip") as archive:
        for r in map(json.loads,(folder/"replay.jsonl").open()):
            if not r.get("paths") or r["k"]!=100:
                continue
            groups[r["method"],"c10" if r["task"]=="c10all" else "c100"].append(r)
            for name in r["paths"].values():
                if name not in cache:
                    cache[name]=breakdown(archive.read("models/"+name))
    result=[]
    for (m,ds),rows in sorted(groups.items()):
        price=defaultdict(float)
        for r in rows:
            for key,name in r["paths"].items():
                if sum(cache[name].values())!=r[key+"_raw"]:
                    raise ValueError("Raw cost mismatch")
                for field,n in cache[name].items():
                    price[field]+=n*8/(16 if key=="shared" else 1)
        cost={k:v/len(rows) for k,v in price.items()}
        result.append(dict(method=m,dataset=ds,n=len(rows),bits=cost,total=sum(cost.values())))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    print(json.dumps(collect(p.parse_args().folder),indent=2))
