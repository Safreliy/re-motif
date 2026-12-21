"""Bind a separate source panel for B without printing held-back input data.

Usage: python -B mosaic22/eval/bind_b.py REF B_URLS OUT SPEED QUALITY E02
Pass an ordered 12-line URL file. No model calls, raw texts or answer labels.
"""
import json
from pathlib import Path
import re
import sys
import urllib.request
from prefixes import tokenizer, chunks, digest, tokhash
from dedup import corpus

DOMAINS = ('technical','code','prose')
BASES = ('https://www.rfc-editor.org/rfc/rfc','https://raw.githubusercontent.com/',
         'https://www.gutenberg.org/cache/epub/')


def family(url):
    if url.startswith(BASES[1]):
        return '/'.join(url.split('/')[:5]).casefold()
    if url.startswith(BASES[2]):
        return re.search(r'epub/[0-9]+/',url)[0]
    return url


def occupied(t, speed, quality, external):
    from mosaic22.draft.dev_inputs import make
    legacy = '\n'.join(corpus())
    prior = [chunks(t.encode(legacy,add_special_tokens=False).ids,12)]
    used = set()
    for entry in list(speed.glob('[SP]??.json'))+list(external.glob('*/[TVF]??.json')):
        record = json.loads(entry.read_bytes())
        used.add(family(record['source']))
        prior.append(chunks(record['ids'],12))
    if len(prior)!=48:
        raise ValueError('incomplete prior source census')
    for split,n in [('open',9),('sealed',90)]:
        rows = (quality/split/'requests.jsonl').read_bytes().splitlines()
        if len(rows)!=n:
            raise ValueError('quality census')
        prior.extend(chunks(json.loads(x)['input_ids'],12) for x in rows)
    prior.extend(chunks(t.encode(make(i),add_special_tokens=False).ids,12) for i in range(15))
    return legacy,prior,used


def select(t, url, i, data, legacy, prior, used):
    key = family(url)
    if not url.startswith(BASES[i%3]) or key in used or key in legacy or digest(data) in legacy:
        raise ValueError('prior family')
    text = data.decode('utf-8-sig',errors='ignore')
    start = (8000,4000,30000)[i%3]
    ids = t.encode(text[start:start+90000],add_special_tokens=False).ids[:8192]
    if len(ids)!=8192 or min(ids)<0 or max(ids)>=248044:
        raise ValueError('invalid prefix')
    worst = 0.
    hashes = {}
    for n in (256,2048,8192):
        hashes[str(n)] = tokhash(ids[:n])
        if hashes[str(n)] in legacy:
            raise ValueError('historical token match')
        grams = chunks(ids[:n],12)
        worst = max(worst,max(len(grams&s)/min(len(grams),len(s)) for s in prior if s))
        if worst>=.1:
            raise ValueError('overlap')
    record = dict(id=f'B{i+1:02d}',domain=DOMAINS[i%3],source=url,source_sha256=digest(data),
                  character_offset=start,token_sha256=hashes,prior_max_12gram=worst)
    prior.append(grams)
    used.add(key)
    return dict(**record,ids=ids)


def build(ref, urls, output, speed, quality, external):
    t = tokenizer(ref/'e22_tokenizer.json')
    blocked = occupied(t,speed,quality,external)
    names = urls.read_text('utf8').splitlines()
    if len(names)!=12:
        raise ValueError('B panel census')
    output.mkdir(parents=True,exist_ok=False)
    rows = []
    for i,url in enumerate(names):
        if not url.startswith(BASES[i%3]):
            raise ValueError('URL')
        cache = ref/('b22_'+digest(url.encode()))
        if not cache.exists():
            with urllib.request.urlopen(url,timeout=25) as response:
                cache.write_bytes(response.read(180000))
        case = select(t,url,i,cache.read_bytes(),*blocked)
        buf = json.dumps(case,sort_keys=True).encode()
        (output/(case['id']+'.json')).write_bytes(buf)
        del case['ids']
        rows.append(dict(**case,file_sha256=digest(buf)))
    encoded = json.dumps(rows,sort_keys=True,indent=2).encode()
    (output/'manifest.json').write_bytes(encoded)
    print('B',len(rows),digest(encoded),max(x['prior_max_12gram'] for x in rows))
    print('queue lock',write_lock(output))


def write_lock(output):
    rows = json.loads((output/'manifest.json').read_bytes())
    sources = [dict(id=r['id'], domain=r['domain'], file_sha256=r['file_sha256'],
                    input_sha256=r['token_sha256']) for r in rows]
    lock = dict(id='B-FUSED-INDEPENDENT-OPEN',sources=sources)
    encoded = json.dumps(lock,sort_keys=True,indent=2).encode()
    (output/'lock.json').write_bytes(encoded)
    return digest(encoded)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
