"""Pinned raw WikiText-2 to document-separated Qwen tokens. No inference or selection here."""
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
import pyarrow.parquet as pq
import hashlib, json, sys, re, shutil
src, dst = map(Path,sys.argv[1:])
dst.mkdir(exist_ok=True)
expected = {
    'config.json': '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd',
    'tokenizer.json': 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4',
    'train-00000-of-00001.parquet': 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7',
    'validation-00000-of-00001.parquet': '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in expected.items():
    assert sha(src/n)==h
enc=Tokenizer.from_file(str(src/'tokenizer.json'))
shutil.copyfile(src/'config.json',dst/'config.json')
meta={'wiki':'Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1',
      'model':'Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca',
      'model.safetensors':'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
      'raw_sha256':expected,'panels':{}}
seen=set()
for split,name in [('train','fit'),('validation','select')]:
    docs=[]
    for line in pq.read_table(src/(split+'-00000-of-00001.parquet'),columns=['text'])['text'].to_pylist():
        if re.fullmatch(r'= [^=].*[^=] =',line.strip()):
            docs.append([])
        if docs:
            docs[-1].append(line)
        else:
            assert not line.strip()
    all_ids=[]; offsets=[0]
    for lines in docs:
        s=''.join(lines).strip()
        # Tiny repeated heading-only records occur in train. Keep validation intact.
        if split=='train' and len(s)<100:
            continue
        signature=hashlib.sha256(' '.join(s.split()).encode()).hexdigest()
        assert signature not in seen
        seen.add(signature)
        ids=enc.encode(s,add_special_tokens=False).ids
        assert len(ids)>1 and 0<=min(ids)<=max(ids)<151936
        all_ids.extend(ids)
        offsets.append(len(all_ids))
    ids_path=dst/(name+'.i32')
    np.array(all_ids,dtype='<i4').tofile(ids_path)
    off_path=dst/(name+'.offsets.json')
    off_path.write_bytes(json.dumps(offsets).encode())
    meta['panels'][name]=dict(documents=len(offsets)-1,tokens=len(all_ids),data_sha256=sha(ids_path),offsets_sha256=sha(off_path))
meta['format']='LE int32 flat tokens, absolute token offsets [0,...,length]. Per article with heading, strip outer whitespace, no BOS/EOS, no cross-document contexts.'
(dst/'index.json').write_bytes((json.dumps(meta,indent=2)+'\n').encode())
print(meta['panels'])
