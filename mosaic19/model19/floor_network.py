"""Pair the m8 q2 floor with the completed m8 run on exactly the same dev documents."""
import json
import hashlib
from pathlib import Path
import torch
from .network import digest,run_layers
from .metrics import score,aggregate

ROOT = Path("summaries")


def read(path):
    return json.loads(path.read_bytes())


def verify(ref):
    base = ref["domain_plans"]["m8"]
    paths = [ROOT/"dp_plan_m8.json",ROOT/"dp_calibration_m8.json",
             ROOT/"dp_plan_m8q2.json",ROOT/"dp_calibration_m8q2.json"]
    assert [digest(p) for p in paths[:2]]==[base["plan_sha256"],base["metadata_sha256"]]
    plan,meta,floor,info = map(read,paths)
    docs = [str(x+j) for x in (200000,250000) for j in range(4)]
    assert base["docs"]==docs
    for i in range(40):
        k = str(i)
        assert ref["configs"]["m8"][k]==dict(dp=6,subset="m8")
        a,b = meta[k],info[k]
        assert a["docs"]==b["docs"]==docs and a["n"]==b["n"]==2048
        assert a["calibration_sha256"]==b["calibration_sha256"]==digest(f"data/domain/L{i:02}_calibration.pt")
        assert a["subset_sha256"]==b["subset_sha256"] and len(a["subset_sha256"])==64
        assert plan[k]==a["bits"] and floor[k]==b["bits"] and len(floor[k])==256
        assert set(floor[k])<={2,3,4,5,6} and b["dropped"]==0
        assert all(0<3*r["payload"]<=805502976 for r in (a,b))
    return dict(plan_sha256=digest(paths[2]),metadata_sha256=digest(paths[3]),docs=docs,
                payload=sum(info[str(i)]["payload"] for i in range(40)))


def valid(log):
    return set(log)==set(map(str,range(40))) and all(len(rows)==21 and all(
        r["routes"]==2048 and 0<=r["excluded"]<=2048 and 0<=r["excluded_mass"]<=r["mass"]+1e-9
        for r in rows) for rows in log.values())


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from tokenizers import Tokenizer
    from mosaic19.controls.packed import load_dp
    src = ROOT/"network_domain.json"
    dest = ROOT/"network_m8q2.json"
    if dest.exists():
        raise FileExistsError(dest)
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
    teacher_log = {}
    class Observed:
        config,device,embed,step = t.config,t.device,t.embed,t.step
        def layer(self,i):
            layer = t.layer(i)
            from .network import track_zero_bits
            track_zero_bits(layer.mlp.experts,i,teacher_log,t.device)
            return layer
    def make_bank(change,i,source):
        return load_dp("model",i,device=t.device,plan="summaries/dp_plan_m8q2.json").eval()
    configs = {"m8q2":{i:dict(dp=6,subset="m8q2") for i in range(40)}}
    states = run_layers(Observed(),docs,configs,make_bank)
    assert valid(teacher_log)
    mixer,head = t.mixer(),t.head()
    rows = []
    for j,(ids,r) in enumerate(zip(docs,prior,strict=True)):
        hidden = {k:mixer(batch[j].to(t.device)) for k,batch in states.items()}
        metrics = score(head,hidden,ids.to(t.device))
        assert metrics["teacher"]==r["metrics"]["teacher"],r["id"]
        rows.append(dict(id=r["id"],domain=r["domain"],token_sha256=r["token_sha256"],
                         metrics=dict(teacher=metrics["teacher"],m8=r["metrics"]["m8"],m8q2=metrics["m8q2"])))
    def group(part):
        return dict(rows=part,summary={k:aggregate([r["metrics"][k] for r in part]) for k in part[0]["metrics"]})
    result = dict(**group(rows[:17]),prose=dict(data=ref["prose"]["data"],**group(rows[17:])),
                  data=ref["data"],tokenizer=ref["tokenizer"],source_sha256=digest(src),
                  configs=dict(m8=ref["configs"]["m8"],**configs),
                  domain_plans=dict(m8=ref["domain_plans"]["m8"],m8q2=provenance),
                  teacher_routes_to_m8_zero=teacher_log)
    if valid(ref.get("m8_routes",{})):
        result["m8_routes"] = ref["m8_routes"]
    with dest.open("x") as f:
        json.dump(result,f,allow_nan=False)
    print(result["summary"],result["prose"]["summary"])


if __name__=="__main__":
    main()
