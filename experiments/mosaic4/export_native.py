"""Archive compact III models and verify equality to the expanded IR in models.zip."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import codec
import export


def build(root, inputs):
    blobs={}
    for src in inputs:
        for path in (src/"native").glob("*.nm4"):
            blob=path.read_bytes()
            assert sha256(blob).hexdigest()+".nm4"==path.name
            blobs[path.name]=blob
    used=set()
    with (root/"cost.csv").open(newline="") as f:
        reader=csv.DictReader(f)
        rows=list(reader)
    with ZipFile(root/"models.zip") as z, (root/"replay.jsonl").open() as log:
        for record,line in zip(rows,log,strict=True):
            item=json.loads(line)
            assert all(str(item[k])==v for k,v in record.items())
            assert record["method"]=="iii_exact"
            native=item["native"]
            stream=[]
            original=[]
            for kind in ("shared","task"):
                name=native["paths"][kind]
                assert name==native[kind+"_sha"]+".nm4"
                stream.append(blobs[name])
                assert len(blobs[name])==native[kind+"_bytes"]
                used.add(name)
                original.append(z.read("models/"+item["paths"][kind]))
            if codec.pack(export.decode(*stream))!=codec.pack(export.decode(*original)):
                raise ValueError("Incorrect III encoding")
            record.update({k:v for k,v in native.items() if k!="paths"})
    assert used and used==blobs.keys()
    with ZipFile(root/"native.zip","w") as z:
        for name in sorted(used):
            z.writestr(ZipInfo("native/"+name),blobs[name])
    with (root/"native.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),"verified models in",len(used),"files")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("inputs",type=Path,nargs="+")
    args=p.parse_args()
    build(args.root,args.inputs)
