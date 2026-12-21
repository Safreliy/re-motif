"""Build raw B1 prefixes from an ordered UTF-8 URL manifest. No source text is committed."""
import hashlib, json, struct, sys, urllib.request, re, zipfile
from pathlib import Path
import tokenizers

def digest(data):
    return hashlib.sha256(data).hexdigest()

def tokhash(ids):
    return digest(struct.pack(f'<{len(ids)}I',*ids))

def render(prompt):
    return ('<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n'
            '<|im_start|>user\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n<think></think>')

def tokenizer(file):
    if digest(file.read_bytes())!='acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e' or tokenizers.__version__!='0.23.3':
        raise ValueError('tokenizer')
    t=tokenizers.Tokenizer.from_file(str(file))
    t.no_padding()
    t.no_truncation()
    return t

def chunks(items,n):
    return set(zip(*(items[i:] for i in range(n))))

def main(ref, urls, output):
    t=tokenizer(ref/'e22_tokenizer.json')
    old=Path('mosaic19/protocol/prose.json').read_bytes()+Path('mosaic19/protocol/spider.json').read_bytes()
    old+=zipfile.ZipFile('context/files/xx-source-b476b238.zip').read('mosaic20/audit/manifest.json')
    z=zipfile.ZipFile('context/files/mosaic21-6123731f.zip')
    for f in ('data/open/prompt-draft.jsonl','data/documents.json','data/ppl_sources.tsv','data/python_cases.py','data/sql_cases.py','results/run03-speed/paired-events.jsonl'):
        old+=z.read('mosaic21/'+f)
    output.mkdir(exist_ok=True)
    records=[]
    past=[]
    for i,url in enumerate(urls.read_text('utf8').splitlines()):
        num=i+1 if i<6 else i-5
        slot=('P' if i<6 else 'S')+f'{num:02d}'
        if i>=18:
            slot=f'P{i-11:02d}'
        file=ref/('e22_2045' if i==0 else f'e22_alt_{i}' if i in (4,10) else f'e22_source_{i}')
        if not file.exists():
            if not url.startswith(('https://www.gutenberg.org/cache/epub/','https://raw.githubusercontent.com/','https://www.rfc-editor.org/rfc/')):
                raise ValueError('source URL')
            with urllib.request.urlopen(url,timeout=25) as r:
                file.write_bytes(r.read(500000))
        raw=file.read_bytes()
        text=raw.decode('utf-8-sig',errors='ignore')[4000:74000]
        ids=t.encode(text,add_special_tokens=False).ids[:8192]
        if len(ids)!=8192:
            raise ValueError(slot)
        h={str(n):tokhash(ids[:n]) for n in [256,2048,8192]}
        if any(s.encode() in old for s in [url,digest(raw),*h.values()]) or ('epub/' in url and re.search(r'epub/\d+/',url)[0].encode() in old):
            raise ValueError('historical collision '+slot)
        sh=chunks(ids,12)
        ov=max((len(sh&s)/min(len(sh),len(s)) for s in past),default=0)
        if ov>=.10:
            raise ValueError('12-token containment '+slot)
        past.append(sh)
        record=dict(id=slot,domain=['technical','code','prose'][i%3],source=url,source_sha256=digest(raw),
                    text_sha256=digest(text.encode()),token_sha256=h,prior_max_12gram=ov)
        records.append(record)
        (output/(slot+'.json')).write_text(json.dumps(dict(**record,ids=ids),sort_keys=True),'utf8')
    for name,start,end in [('pilot',0,6),('sealed',6,18),('batch',18,20)]:
        if start>=len(records):
            continue
        data=json.dumps(records[start:end],sort_keys=True,indent=2).encode()
        (output/(name+'.json')).write_bytes(data)
        print(name,len(records[start:end]),digest(data))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
