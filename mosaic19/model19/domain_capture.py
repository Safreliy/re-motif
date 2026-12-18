"""One teacher pass for domain-controlled DP6 calibration, never reads dev/test."""
from pathlib import Path
import json
import hashlib
import torch
from .capture import capture,save
from .energy import reduce_energy

GROUPS = {"t4":list(range(200000,200004)), "t4extra":list(range(200004,200008)),
          "prose":list(range(250000,250004))}


def load_docs(tokenizer):
    docs = []
    for root,n in (("data",8),("prose/data",4)):
        lines = (Path(root)/"calibration.jsonl").read_text("utf-8-sig").splitlines()
        for line in lines[:n]:
            r = json.loads(line)
            assert r["split"]=="calibration"
            ids = torch.tensor(tokenizer.encode(r["text"],add_special_tokens=False).ids[:256])[None,:]
            assert ids.shape==(1,256)
            docs.append((r["id"],ids))
    assert [i for i,_ in docs]==sum(GROUPS.values(),[])
    return docs


def collect(rows, report):
    assert len(rows)==12
    for j,key in enumerate(GROUPS):
        part = rows[4*j:4*j+4]
        assert [int(r["doc"][0]) for r in part]==GROUPS[key]
        e,c = zip(*(reduce_energy(row) for row in part))
        assert sum(c).sum()==8192
        report[key]["counts"].append(sum(c).tolist())
        report[key]["energy"].append(sum(e).tolist())


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from tokenizers import Tokenizer
    t = Teacher()
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    docs = load_docs(tok)
    output = Path("data/domain")
    output.mkdir(exist_ok=True)
    states = [t.embed(ids).cpu() for _,ids in docs]
    hashes = {doc:hashlib.sha256(ids.int().numpy().tobytes()).hexdigest() for doc,ids in docs}
    assert len(set(hashes.values()))==12
    report = {k:dict(docs=group,token_sha256=[hashes[i] for i in group],energy=[],counts=[])
              for k,group in GROUPS.items()}
    receipts = []
    for i in range(40):
        layer = t.layer(i)
        rows = []
        def hook(module,a,out):
            row = capture(module,a,out)
            row.update(doc=[str(doc)]*256,pos=torch.arange(256),token=ids.flatten())
            rows.append(row)
        h = layer.mlp.experts.register_forward_hook(hook)
        for j,(doc,ids) in enumerate(docs):
            states[j] = t.step(layer,states[j].to(t.device),ids).cpu()
        h.remove()
        collect(rows,report)
        receipts.append(save(rows,i,"calibration",output,True))
        for name,obj in (("teacher_domain",receipts),("energy_domain",report)):
            tmp = Path("summaries")/(name+".tmp")
            tmp.write_text(json.dumps(obj,allow_nan=False))
            tmp.replace(tmp.with_suffix(".json"))
        print(i,receipts[-1]["sha256"],flush=True)
        del layer,rows


if __name__=="__main__":
    main()
