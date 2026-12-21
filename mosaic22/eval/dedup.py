"""Audit source IDs, normalized bodies, token and character overlap without emitting labels."""
import json,re,sys,zipfile,unicodedata
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from prefixes import tokenizer,render,tokhash,digest,chunks

def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())

def corpus():
    files=['mosaic19/protocol/prose.json','mosaic19/protocol/spider.json']
    for name in files:
        yield Path(name).read_text('utf8')
    z=zipfile.ZipFile('context/files/xx-source-b476b238.zip')
    for f in ('manifest.json','sql_audit.json'):
        yield z.read('mosaic20/audit/'+f).decode()
    z=zipfile.ZipFile('context/files/mosaic21-6123731f.zip')
    for f in ('open/prompt-draft.jsonl','documents.json','ppl_sources.tsv','python_cases.py','sql_cases.py','replay/full-manifest.json','replay/diagnostics/references.jsonl'):
        yield z.read('mosaic21/data/'+f).decode()

def audit(ref,quality,prefixes):
    t=tokenizer(ref/'e22_tokenizer.json')
    template=(ref/'e22_chat_template.jinja').read_bytes()
    if digest(template)!='33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0':
        raise ValueError('template SHA')
    src=re.sub(r'{%- (?:end)?generation -%}','',template.decode())
    jinja=ImmutableSandboxedEnvironment().from_string(src)
    def grams(text):
        text=norm(text)
        return chunks(t.encode(text,add_special_tokens=False).ids,8),set(text[i:i+24] for i in range(len(text)-23))
    old='\n'.join(corpus())
    prior=[grams(old)]
    for file in prefixes.glob('[PS]??.json'):
        prior.append(grams(t.decode(json.loads(file.read_bytes())['ids'])))
    seen=set()
    maximum=[0.,0.]
    for split in ['open','sealed']:
        prompts=(quality/split/'prompts.jsonl').read_bytes().splitlines()
        req=(quality/split/'requests.jsonl').read_bytes().splitlines()
        if len(req)!={'open':9,'sealed':90}[split]:
            raise ValueError('census')
        for p,q in zip(prompts,req,strict=True):
            row,b=map(json.loads,[p,q])
            prompt=row['prompt']
            text=jinja.render(messages=[dict(role='user',content=prompt)],enable_thinking=False,add_generation_prompt=True)
            ids=t.encode(text,add_special_tokens=False).ids
            if (text!=render(prompt) or ids!=b['input_ids'] or tokhash(ids)!=b['input_sha256'] or
                '<|' in prompt or b['case_id']!=row['id'] or digest(prompt.encode())!=row['text_sha256']):
                raise ValueError('render or token mismatch')
            keys={row['family'],row['source'],row['text_sha256'],b['input_sha256']}
            if keys & seen or any(k in old for k in keys):
                raise ValueError('historical identifier collision '+b['case_id'])
            seen.update(keys)
            # Ignore shared prompt instructions and mechanical DDL in near-duplicate screening.
            body=prompt.split('\n\n',1)[1]
            if row['domain']=='sql':
                body=body.split('\n',2)[-1]
            if norm(body) in norm(old):
                raise ValueError('exact historical prompt body')
            g=grams(body)
            for x in prior:
                for i in range(2):
                    overlap=len(g[i]&x[i])/max(1,len(g[i]))
                    if overlap>=0.65:
                        raise ValueError('near duplicate '+b['case_id'])
                    maximum[i]=max(maximum[i],overlap)
            prior.append(g)
    print(json.dumps(dict(cases=len(seen)//4,peak_8token=maximum[0],peak_24char=maximum[1],
                          template_matches=99,timing_prefixes=len(prior)-100)))

if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
