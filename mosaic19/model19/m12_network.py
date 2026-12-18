"""Teacher and m12 only. Pair against validated t8 and m8 document metrics from job 308."""
import hashlib
import json
from pathlib import Path
import torch
from .metrics import score,aggregate
from .network import digest,run_layers

ROOT = Path("summaries")
SOURCE_SHA = "b8e57027314c8c0eaa69014f4dd8e46042efe04ce7dfc1137378557c7e31add4"


def read(path):
    return json.loads(path.read_bytes())


def verify(ref):
    receipts = {str(r["layer"]):r for r in read(ROOT/"teacher_domain.json")}
    layers = set(map(str,range(40)))
    assert set(receipts)==layers
    tech = list(map(str,range(200000,200008)))
    books = list(map(str,range(250000,250004)))
    provenance = {}
    for name,docs in (("t8",tech),("m8",tech[:4]+books),("m12",tech+books)):
        plan = ROOT/f"dp_plan_{name}.json"
        meta = ROOT/f"dp_calibration_{name}.json"
        bits,info = read(plan),read(meta)
        assert set(bits)==set(info)==layers
        for k,row in info.items():
            assert row["docs"]==docs and row["n"]==len(docs)*256
            assert row["bits"]==bits[k] and len(bits[k])==256 and set(bits[k])<={0,2,3,4,5,6}
            assert 0<row["payload"]*3<=805502976
            assert row["calibration_sha256"]==receipts[k]["sha256"]
            if name=="m12":
                assert digest(f"data/domain/L{int(k):02}_calibration.pt")==row["calibration_sha256"]
            else:
                assert ref["configs"][name][k]==dict(dp=6,subset=name)
        provenance[name] = dict(plan_sha256=digest(plan),metadata_sha256=digest(meta),docs=docs,
                                payload=sum(row["payload"] for row in info.values()))
        if name!="m12":
            assert provenance[name]==ref["domain_plans"][name]
    return provenance


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from tokenizers import Tokenizer
    from mosaic19.controls.packed import load_dp
    src = ROOT/"network_domain.json"
    dest = ROOT/"network_m12.json"
    if dest.exists():
        raise FileExistsError(dest)
    assert digest(src)==SOURCE_SHA
    ref = read(src)
    provenance = verify(ref)
    assert digest("model/tokenizer.json")==ref["tokenizer"]
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    docs,prior = [],[]
    for path,g,n in ((Path("data/dev.jsonl"),ref,17),(Path("prose/data/dev.jsonl"),ref["prose"],4)):
        assert digest(path)==g["data"] and len(g["rows"])==n
        for line,r in zip(path.read_text("utf-8-sig").splitlines()[:n],g["rows"],strict=True):
            d = json.loads(line)
            assert d["split"]=="dev" and d["id"]==r["id"] and d["domain"]==r["domain"]
            ids = torch.tensor(tok.encode(d["text"],add_special_tokens=False).ids[:256])[None,:]
            assert ids.numel()==256 and hashlib.sha256(ids.int().numpy().tobytes()).hexdigest()==r["token_sha256"]
            docs.append(ids)
            prior.append(r)
    t = Teacher()
    def make_bank(change,i,source):
        return load_dp("model",i,device=t.device,plan="summaries/dp_plan_m12.json").eval()
    configs = {"m12":{i:dict(dp=6,subset="m12") for i in range(40)}}
    states = run_layers(t,docs,configs,make_bank)
    assert digest(ROOT/"dp_plan_m12.json")==provenance["m12"]["plan_sha256"]
    mixer,head = t.mixer(),t.head()
    rows = []
    for j,(ids,r) in enumerate(zip(docs,prior,strict=True)):
        hidden = {k:mixer(batch[j].to(t.device)) for k,batch in states.items()}
        metrics = score(head,hidden,ids.to(t.device))
        assert metrics["teacher"]==r["metrics"]["teacher"],r["id"]
        rows.append(dict(id=r["id"],domain=r["domain"],token_sha256=r["token_sha256"],
                         metrics=dict(teacher=metrics["teacher"],t8=r["metrics"]["t8"],
                                      m8=r["metrics"]["m8"],m12=metrics["m12"])))
    def group(part):
        return dict(rows=part,summary={k:aggregate([r["metrics"][k] for r in part]) for k in part[0]["metrics"]})
    result = dict(**group(rows[:17]),prose=dict(data=ref["prose"]["data"],**group(rows[17:])),
                  data=ref["data"],tokenizer=ref["tokenizer"],source_sha256=digest(src),
                  configs=dict(t8=ref["configs"]["t8"],m8=ref["configs"]["m8"],**configs),
                  domain_plans=provenance)
    with dest.open("x") as f:
        json.dump(result,f,allow_nan=False)
    print(result["summary"],result["prose"]["summary"])


if __name__=="__main__":
    main()
