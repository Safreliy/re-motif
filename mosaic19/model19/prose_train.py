"""Capture the missing four prose train documents only, in one teacher pass."""
import hashlib
import json
from pathlib import Path
import torch
from .capture import capture,save
from .network import digest

LAYERS = (0,3,20,37)
TRAIN_SHA = "9befedf508c6638e9e2f72998f6c730cc11c1066e43cd92bc1b205fc881f074c"


def load_docs(tok):
    source = Path("prose/data/train.jsonl")
    assert digest(source)==TRAIN_SHA
    docs = []
    for j,line in enumerate(source.read_text("utf-8").splitlines()[:4]):
        item = json.loads(line)
        assert item["id"]==150000+j and item["split"]=="train" and item["domain"]=="prose"
        assert hashlib.sha256(item["text"].encode()).hexdigest()==item["sha256"]
        ids = torch.tensor(tok.encode(item["text"],add_special_tokens=False).ids[:256])[None,:]
        assert ids.shape==(1,256)
        docs.append((str(item["id"]),ids))
    assert len(docs)==4
    return docs


@torch.inference_mode()
def main():
    from .teacher import Teacher
    from tokenizers import Tokenizer
    out = Path("data/prose")
    out.mkdir(parents=True,exist_ok=True)
    summary = Path("summaries/teacher_prose_train.json")
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.no_padding()
    tok.no_truncation()
    docs = load_docs(tok)
    hashes = {d:hashlib.sha256(ids.int().numpy().tobytes()).hexdigest() for d,ids in docs}
    assert len(set(hashes.values()))==4
    previous = json.loads(summary.read_bytes()) if summary.exists() else []
    complete = set()
    for entry in previous:
        i = entry["layer"]
        assert i in LAYERS and entry["token_sha256"]==hashes and entry["source_sha256"]==TRAIN_SHA
        assert digest(out/f"L{i:02}_train.pt")==entry["sha256"]
        complete.add(i)
    missing = set(LAYERS)-complete
    if not missing:
        return
    t = Teacher()
    states = [t.embed(ids).cpu() for _,ids in docs]
    for i in range(max(missing)+1):
        layer = t.layer(i)
        rows = []
        if i in missing:
            def hook(module,args,output):
                row = capture(module,args,output)
                row.update(pos=torch.arange(256),token=ids.flatten(),doc=[doc]*256)
                rows.append(row)
            handle = layer.mlp.experts.register_forward_hook(hook)
        for j,(doc,ids) in enumerate(docs):
            states[j] = t.step(layer,states[j].to(t.device),ids).cpu()
        if i in missing:
            handle.remove()
            assert len(rows)==4
            receipt = save(rows,i,"train",out,True)
            assert receipt["tokens"]==1024 and sum(receipt["counts"])==8192
            receipt.update(source_sha256=TRAIN_SHA,token_sha256=hashes)
            previous.append(receipt)
            tmp = summary.with_suffix(".tmp")
            tmp.write_text(json.dumps(previous,allow_nan=False))
            tmp.replace(summary)
            print(i,receipt["sha256"],flush=True)
        del layer,rows


if __name__=="__main__":
    main()
