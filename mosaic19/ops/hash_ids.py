"""Reconcile the original int64 residual token hashes with int32 sequence audits."""
from pathlib import Path
import hashlib,json
from tokenizers import Tokenizer
import struct

def digest(ids,code):
    return hashlib.sha256(struct.pack('<'+str(len(ids))+code,*ids)).hexdigest()
tok=Tokenizer.from_file('model/tokenizer.json')
tok.no_padding()
tok.no_truncation()
rowset=json.loads(Path('summaries/ops_residual.json').read_bytes())['rows']
out=[]
for root in ['data','prose/data']:
    for line in Path(root,'dev.jsonl').read_text('utf8').splitlines():
        row=json.loads(line)
        ids=tok.encode(row['text'],add_special_tokens=False).ids[:256]
        old=digest(ids,'q')
        selected=[r for r in rowset if r['source']==root and r['doc']==row['id']]
        assert len(selected)==8 and all(r['token_sha']==old for r in selected)
        out.append(dict(source=root,doc=row['id'],n=len(ids),token_sha_i64=old,token_sha_i32=digest(ids,'i')))
Path('summaries/ops_sequences.json').write_text(json.dumps(out))
