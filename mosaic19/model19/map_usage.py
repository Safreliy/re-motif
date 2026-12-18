"""Count real dev assignments by center membership and relative coefficient size."""
import csv
import json
from pathlib import Path
import sys
from .plans import model_plan


def usage(root):
    def read(file):
        return json.loads((root/file).read_bytes())
    manifest = read("banks_all_K176_q4x131_0_40.json")
    capture = {(r["layer"],r["split"]):r for r in read("teacher_all.json")}
    for i,path in model_plan(176,"full")["bank40"].items():
        info = manifest[str(i)]
        bank = read(f"bank_{Path(path).stem}.json")
        assert bank["path"].replace(chr(92),"/")==info["path"]==path
        assert all(bank[k]==info[k] for k in ("sha256","bytes"))
        assert bank["trained"]["moe_nmse"]==info["dev"]
        for split in ("train","calibration","dev"):
            assert bank["inputs"][split]["sha256"]==capture[i,split]["sha256"]
        freq = capture[i,"dev"]["counts"]
        for center in (True,False):
            records = []
            for j,(a,n,ids) in enumerate(zip(bank["coef"],freq,bank["ids"],strict=True)):
                if (j in bank["centers"])!=center:
                    continue
                lo,hi = sorted(map(abs,a))
                if lo>0:
                    assert ids[0]!=ids[1]
                records.append((n,lo/hi if hi else 0))
            yield dict(layer=i,center=int(center),maps=len(records),
                       two=sum(v>0 for n,v in records),routes=sum(n for n,v in records),
                       routes_two=sum(n for n,v in records if v>0),
                       routes_1pct=sum(n for n,v in records if v>=.01),
                       routes_10pct=sum(n for n,v in records if v>=.10))


if __name__=="__main__":
    rows = list(usage(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
