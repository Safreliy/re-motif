"""E-02 source binding. Keep sealed URLs and all token sequences outside git."""
from pathlib import Path
import sys,json,urllib.request,re
from prefixes import tokenizer,chunks,digest,tokhash
from dedup import corpus

DOMAINS=('technical','code','prose')
def blocked(speed,quality):
    # Fingerprint arrays only. No raw S/Q documents or answer keys.
    banned=set()
    identities=set()
    for f in speed.glob('[PS]??.json'):
        d=json.loads(f.read_bytes())
        banned.update(chunks(d['ids'],12))
        identities.add(digest(d['source'].encode()))
    for split in ('open','sealed'):
        for line in (quality/split/'requests.jsonl').read_bytes().splitlines():
            banned.update(chunks(json.loads(line)['input_ids'],12))
    return banned,identities

def build(ref,urls,output,speed,quality):
    t=tokenizer(ref/'e22_tokenizer.json')
    old='\n'.join(corpus())
    banned,identities=blocked(speed,quality)
    banned.update(chunks(t.encode(old,add_special_tokens=False).ids,12))
    names=urls.read_text('utf8').splitlines()
    if len(names)!=27 or len(set(names))!=27:
        raise ValueError('invalid census')
    for split,prefix,start,num in [('train','T',0,6),('pilot','V',6,3),('eval','F',9,18)]:
        records=[]
        base=output/split
        base.mkdir(parents=True,exist_ok=False)
        for i in range(start,start+num):
            url=names[i]
            name=f'{prefix}{i-start+1:02d}'
            if digest(url.encode()) in identities or url in old or ('epub/' in url and re.search(r'epub/\d+/',url)[0] in old):
                raise ValueError('prior source '+name)
            file=ref/(('e02_new_' if i in (2,4) else 'e02_')+str(i))
            if not file.exists():
                if not url.startswith(('https://www.gutenberg.org/cache/epub/','https://raw.githubusercontent.com/','https://www.rfc-editor.org/rfc/')):
                    raise ValueError('source URL')
                with urllib.request.urlopen(url,timeout=25) as r:
                    file.write_bytes(r.read(120000))
            b=file.read_bytes()
            # Skip licensing and recurrent table-of-contents sections.
            text=b.decode('utf-8-sig',errors='ignore')
            start_at=30000 if i%3==2 else 8000
            if digest(b) in old:
                raise ValueError('prior file '+name)
            for offset in range(start_at,len(text),1024):
                ids=t.encode(text[offset:offset+4000],add_special_tokens=False).ids[:64]
                grams=chunks(ids,12)
                if len(ids)==64 and len(set(ids))>=24 and not grams & banned and tokhash(ids) not in old:
                    break
            else:
                raise ValueError('insufficient disjoint input '+name)
            banned.update(grams)
            doc=dict(id=name,domain=DOMAINS[i%3],source=url,source_sha256=digest(b),
                     character_offset=offset,token_sha256=tokhash(ids))
            data=json.dumps(dict(**doc,ids=ids),sort_keys=True).encode()
            (base/(name+'.json')).write_bytes(data)
            records.append(dict(**doc,file_sha256=digest(data)))
        buf=json.dumps(records,indent=2,sort_keys=True).encode()
        (base/'manifest.json').write_bytes(buf)
        print(split,len(records),digest(buf))

if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
