"""Final Spider MCQ using codex-6 #317 rules. Run dev check before approval."""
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
        if split not in ("dev","test") or d["split"]!=split or d['domain']!='sql':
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


def evaluate(predict, logits=None, *, split=None):
    if logits is None:
        tasks = prompts(split)
        return summarize(tasks,[predict(d['ids'],d['choices']) for d in tasks])
    tasks = predict
    return {name:summarize(tasks,[z[i,d['choices']].float().tolist() for i,d in enumerate(tasks)])
            for name,z in logits.items()}


SOURCES = {
    'dev': '47e038e780f50c8f82928326f2c355cc97ce5f86c3b2ac99994eefaeb99be2fe',
    'test': '867b5a18264bee984b530903e99c5e7d1fb0bb17ebfe81324efb21d66869bfb0',
}
TOKENIZER = 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'


def manifest_path(split):
    if split not in SOURCES:
        raise ValueError('explicit dev or test required')
    return Path(f'summaries/sql_{split}.json')


def generate(split):
    manifest_path(split)
    from tokenizers import Tokenizer
    raw = Path(f'data/spider/{split}.jsonl').read_bytes()
    model = Path('model/tokenizer.json')
    if sha(raw) != SOURCES[split] or sha(model.read_bytes()) != TOKENIZER:
        raise ValueError('Spider/tokenizer SHA mismatch')
    tok = Tokenizer.from_file(str(model))
    tok.no_padding()
    tok.no_truncation()
    tasks = build([json.loads(s) for s in raw.decode('utf-8-sig').splitlines()],
                  lambda s: tok.encode(s, add_special_tokens=False).ids, split)
    if any(t['choices'] != [357,417,351,414] for t in tasks):
        raise ValueError('unexpected answer mask')
    return tasks, dict(source=sha(raw), tokenizer=TOKENIZER, script=sha(Path(__file__).read_bytes()),
                       tasks=[dict(length=len(d['ids']), **{k:v for k,v in d.items() if k!='ids'})
                              for d in tasks])


def prompts(split):
    frozen = json.loads(manifest_path(split).read_text('utf-8-sig'))
    tasks, actual = generate(split)
    if split == 'dev':
        actual['script'] = frozen['script']  # legacy script, same tasks
    if frozen != actual:
        raise ValueError('SQL manifest mismatch')
    return tasks


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', required=True, choices=list(SOURCES))
    split = parser.parse_args().split
    path = manifest_path(split)
    if split == 'test':
        # Only after the conductor freezes the variants and approves opening.
        tasks, manifest = generate(split)
        with path.open('x', encoding='utf8') as f:
            json.dump(manifest, f, indent=2)
    else:
        from mosaic19.adapters import sql
        tasks = prompts(split)
        if tasks != sql.prompts():
            raise ValueError('legacy dev tasks differ')
        scores = [[float(i==j%4) for i in range(4)] for j in range(len(tasks))]
        if summarize(tasks, scores) != sql.summarize(tasks, scores):
            raise ValueError('scoring differs')
        check = dict(n=len(tasks), db=len({d['db_sha256'] for d in tasks}),
                     tokens=sum(len(d['ids']) for d in tasks), identical=True,
                     mask=tasks[0]['choices'], manifest=sha(path.read_bytes()),
                     legacy=sha(Path(sql.__file__).read_bytes()), script=sha(Path(__file__).read_bytes()))
        Path('summaries/sql_final_dev_check.json').write_text(json.dumps(check, indent=2), 'utf8')
        print(check)
    print(path, sha(path.read_bytes()), len(tasks))


if __name__ == '__main__':
    main()
