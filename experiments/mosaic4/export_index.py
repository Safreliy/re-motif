"""Map every deployment to its immutable raw result and verify archive contents."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from export_merge import line_key

FIELDS=("method","task","k","seed","support","n","reference_correct","correct","disagree",
        "shared_bytes","task_bytes","shared_sha","task_sha","checkpoint_sha256","predictions_sha256")


def index(folder,ledgers):
    refs={}
    for file in sorted(ledgers):
        for n,line in enumerate(file.open(encoding="utf-8"),1):
            row=json.loads(line)
            key=line_key(row)
            if key in refs:
                raise ValueError(f"Repeated key {key}")
            refs[key]=dict(raw_file=file.name,raw_line=n,raw_checkpoint=row["checkpoint"],
                digest=row["sha256"],official_pred_sha256=sha256(bytes(row["pred"])).hexdigest())
    listed=[]
    checked={}
    with ZipFile(folder/"models.zip") as z:
        for line in (folder/"replay.jsonl").open():
            row=json.loads(line)
            key=line_key(row)
            ref=refs.pop(key)
            if ref.pop("digest")!=row["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint mismatch {key}")
            if bool(row["disagree"])!=(row["predictions_sha256"]!=ref["official_pred_sha256"]):
                raise ValueError(f"Prediction mismatch {key}")
            item={name:row[name] for name in FIELDS}
            item.update(ref)
            item.update(status="archived" if row.get("paths") else "CNN weights omitted",
                        shared_path="",task_path="")
            if not row.get("paths") and key[0] not in ("cnn","cnn_aug"):
                raise ValueError(f"Missing file {key}")
            for field,name in row.get("paths",{}).items():
                full="models/"+name
                if full not in checked:
                    data=z.read(full)
                    checked[full]=(len(data),sha256(data).hexdigest())
                if checked[full]!=(item[field+"_bytes"],item[field+"_sha"]):
                    raise ValueError(f"Bad stream {key}")
                item[field+"_path"]=full
            listed.append(item)
        if set(checked)!=set(z.namelist()) or len(checked)!=len(z.namelist()) or refs:
            raise ValueError("Incomplete index or duplicate archive member")
    with (folder/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(listed[0]))
        writer.writeheader()
        writer.writerows(listed)
    print(f"{len(listed)} runs, {len(checked)} verified files")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("ledger",type=Path,nargs="+")
    args=p.parse_args()
    index(args.folder,args.ledger)
