"""Fixed Spider dev aggregate recognition. No SQL execution or model calls in setup."""
import hashlib
import json
import math
from pathlib import Path
import re
import struct

OPS = ('AVG','MAX','MIN','SUM')
PAT = re.compile(r'\b(avg|max|min|sum)\s*\(\s*([\w.]+)\s*\)',re.I)
LABELS = 'ABCD'


def sha(s):
    return hashlib.sha256(s.encode() if isinstance(s,str) else s).hexdigest()


def build(records, encode, split="dev"):
    pools = {}
    for d in sorted(records,key=lambda d:sha('1901/'+str(d['id']))):
        if split not in ("train","calibration","dev") or d["split"]!=split or d['domain']!='sql':
            raise ValueError('invalid SQL split')
        query = ' '.join(d['query'].split())
        found = list(PAT.finditer(query))
        if len(found)!=1 or any(c in query for c in "'\""):
            continue
        m = found[0]
        op = m[1].upper()
        pool = pools.setdefault(d['db_id'],{})
        key = query.lower().rstrip(';')
        pool.setdefault(key,(d,query,m,op))
    # DB round robin, deterministic hashes for both labels and distractors.
    dbs = sorted(pools,key=lambda db:sha('1901/'+db))
    out = []
    seen = set()
    labels = []
    for turn in range(max((len(p) for p in pools.values()),default=0)):
        for db in dbs:
            if turn>=len(pools[db]):
                continue
            d,query,m,op = list(pools[db].values())[turn]
            question = ' '.join(d['question'].split())
            if question.lower() in seen:
                continue
            if not labels:
                labels = sorted(range(4),key=lambda i:sha(f"1901/{len(out)}/{i}"))
            gold = labels[-1]
            options = sorted(set(OPS)-{op},key=lambda v:sha(f"1901/{d['id']}/{v}"))
            options.insert(gold,op)
            prompt = 'Choose the SQL query that answers the question. Respond with A, B, C or D only.\nQuestion: '+question+'\n'
            for label,fn in zip(LABELS,options):
                prompt += f'{label}. '+query[:m.start()]+fn+'('+m[2]+')'+query[m.end():]+'\n'
            prompt += 'Answer:'
            ids = encode(prompt)
            if len(ids)>256:
                continue
            tails = [encode(prompt+' '+l) for l in LABELS]
            if any(t[:-1]!=ids for t in tails) or len({t[-1] for t in tails})!=4:
                raise ValueError('answer is not one distinct token')
            seen.add(question.lower())
            labels.pop()
            out.append(dict(id=d['id'],db_sha256=sha(db),gold=gold,ids=ids,
                            choices=[t[-1] for t in tails],prompt_sha256=sha(prompt),
                            token_sha256=sha(struct.pack(f'<{len(ids)}i',*ids))))
            if len(out)==24:
                break
        if len(out)==24:
            break
    n = len(out)//4*4
    if n<4:
        raise ValueError('insufficient eligible tasks')
    return sorted(out[:n],key=lambda d:len(d['ids']))


def prompts():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    src = Path('data/spider/dev.jsonl')
    return build([json.loads(s) for s in src.read_text('utf-8-sig').splitlines()],
                 lambda s:tok.encode(s,add_special_tokens=False).ids)


def summarize(tasks, scores):
    rows = []
    for d,z in zip(tasks,scores,strict=True):
        if len(z)!=4 or not all(math.isfinite(x) for x in z):
            raise ValueError('invalid scores')
        g = d['gold']
        pred = max(range(4),key=z.__getitem__)
        row = {k:v for k,v in d.items() if k not in ('choices','ids')}
        row.update(pred=pred,correct=int(pred==g),margin=z[g]-max(z[i] for i in range(4) if i!=g),
                   nll=math.log(sum(math.exp(x-max(z)) for x in z))+max(z)-z[g])
        rows.append(row)
    correct = sum(r['correct'] for r in rows)
    return dict(n=len(rows),correct=correct,accuracy=correct/len(rows),rows=rows,
                nll=sum(r['nll'] for r in rows)/len(rows))


def evaluate(predict, logits=None):
    if logits is None:
        tasks = prompts()
        return summarize(tasks,[predict(d['ids'],d['choices']) for d in tasks])
    tasks = predict
    return {name:summarize(tasks,[z[i,d['choices']].float().tolist() for i,d in enumerate(tasks)])
            for name,z in logits.items()}


if __name__=='__main__':
    tasks = prompts()
    manifest = dict(source=sha(Path('data/spider/dev.jsonl').read_bytes()),
                    tokenizer=sha(Path('model/tokenizer.json').read_bytes()),
                    script=sha(Path(__file__).read_bytes()),
                    tasks=[dict(length=len(d['ids']),**{k:v for k,v in d.items() if k!='ids'}) for d in tasks])
    with Path('summaries/sql_dev.json').open('x',encoding='utf8') as f:
        json.dump(manifest,f,indent=2)
    print(len(tasks),len({d['db_sha256'] for d in tasks}),sum(len(d['ids']) for d in tasks))
