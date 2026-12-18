"""Cross-check the four train captures and the B7 m8 consumer from public receipts."""
import hashlib
import json
from pathlib import Path
import sys


def check(new,old):
    def read(name):
        return json.loads(next(p/name for p in (new,old) if (p/name).exists()).read_bytes())
    prose = read("teacher_prose_train.json")
    source = read("prose.json")
    order = [str(i) for i in range(150000,150004)]
    assert order==[str(r["id"]) for r in source["docs"] if r["split"]=="train"][:4]
    train_sha = source["files"]["train"]["sha256"]
    assert any(r["path"]=="prose/data/train.jsonl" and r["sha256"]==train_sha
               for r in map(json.loads,(old/"registry.jsonl").read_bytes().splitlines()))
    hashes = prose[0]["token_sha256"]
    assert list(hashes)==order and len(set(hashes.values()))==4
    assert all(len(bytes.fromhex(v))==32 for v in hashes.values())
    tech = {r["layer"]:r["sha256"] for r in read("teacher_all.json") if r["split"]=="train"}
    cal = {r["layer"]:r["sha256"] for r in read("teacher_domain.json")}
    pilot = read("b7m8_pilot.json")
    assert pilot["plan"]==hashlib.sha256((new/"dp_plan_m8.json").read_bytes()).hexdigest()
    for i,r,s in zip((0,3,20,37),prose,pilot["rows"],strict=True):
        assert r["layer"]==s["layer"]==i and r["split"]=="train"
        assert r["source_sha256"]==train_sha and r["token_sha256"]==hashes
        assert r["identity_max_abs"]==0 and r["tokens"]==1024 and sum(r["counts"])==8192
        a = s["inputs"]
        assert a["train"]==list(map(str,range(100000,100004)))+order
        assert a["calibration"]==list(map(str,range(200000,200004)))+list(map(str,range(250000,250004)))
        assert a["sha"]==dict(tech=tech[i],prose=r["sha256"],technical=cal[i],books=cal[i])
        print(i,r["sha256"])
    print(hashes)


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
