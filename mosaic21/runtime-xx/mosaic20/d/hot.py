"""Select exact PLE rows using only XX mixed train, without running other layers."""
import hashlib
import json
from pathlib import Path


def even(ids,n):
    """Midpoints of equal-width strata of sorted observed IDs."""
    ordered = sorted(ids)
    assert 0<=n<=len(ordered)
    return [ordered[(2*i+1)*len(ordered)//(2*n)] for i in range(n)]


def mixed(model,path):
    import torch
    from tokenizers import Tokenizer
    from unittest.mock import patch
    from mosaic19.inference.scoring import check_document
    from mosaic19.model19.teacher import hf
    from mosaic19.ple import PLETable
    from mosaic19.ple.probe import Record
    from mosaic19.ple.hybrid import layout

    tok = Tokenizer.from_file(str(model/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    cfg = hf.Qwen4MoeTextConfig.from_pretrained(model,local_files_only=True)
    record = Record()
    with patch.object(torch.nn,'Embedding',return_value=record):
        emb = hf.Qwen4MoeTextNGramEmbedding(cfg,2048,1)
    for k,v in layout(model).items():
        setattr(emb,k,v)
    raw = path.read_bytes()
    ids = []
    for line in raw.decode('utf-8-sig').splitlines():
        doc = json.loads(line)
        check_document(doc,'train')
        seq = tok.encode(doc['text'],add_special_tokens=False).ids[:256]
        emb(torch.tensor([seq]),cache=None)
        ids.append(record.ids.flatten())
    keys,counts = torch.cat(ids).unique(sorted=True,return_counts=True)
    source = PLETable(model,device='cpu')
    # For binary signs, the optimal row magnitude is the mean absolute value.
    # This proxy omits extra error from magnitude packing.
    v = source.dequant(source.raw_rows(keys).cuda()).float().abs().var(-1,unbiased=False).cpu()
    order = (v.double()*counts).argsort(descending=True,stable=True)
    return keys[order].tolist(),hashlib.sha256(raw).hexdigest()
