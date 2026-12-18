"""Cross-tabulate DP6 zero bits and K176 noncenters on teacher routes only."""
import csv
import json
import sys
from pathlib import Path


def compare(roots):
    def read(name):
        path = next(root/name for root in roots if (root/name).is_file())
        return json.loads(path.read_bytes())
    meta = read("dp_calibration.json")
    plan = read("dp_plan.json")
    capture = {(r["layer"],r["split"]):r for r in read("teacher_all.json")}
    assert len(capture)==120 and set(meta)==set(plan)==set(map(str,range(40)))
    for i in range(40):
        row = meta[str(i)]
        bits = plan[str(i)]
        assert bits==row["bits"] and len(bits)==256 and set(bits)<={0,2,3,4,5,6}
        assert row["docs"]==list(map(str,range(200000,200004))) and row["n"]==1024
        assert 0<3*row["payload"]<=805502976
        assert row["calibration_sha256"]==capture[i,"calibration"]["sha256"]
        bank = read(f"bank_L{i:02}_K176_S2_R0_all_q4x131.json")
        centers = set(bank["centers"])
        assert len(centers)==176
        for split in ("train","calibration","dev"):
            r = capture[i,split]
            assert bank["inputs"][split]["sha256"]==r["sha256"]
            groups = dict(both=0,dp_only=0,center_only=0,neither=0)
            for j,(n,b) in enumerate(zip(r["counts"],bits,strict=True)):
                key = (("neither","center_only"),("dp_only","both"))[bool(b)][j in centers]
                groups[key] += n
            assert sum(groups.values())==r["tokens"]*8
            if split=="calibration":
                assert groups["neither"]+groups["center_only"]==row["dropped"]
            yield dict(layer=i,split=split,**groups)


if __name__=="__main__":
    rows = list(compare(list(map(Path,sys.argv[1:]))))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
