"""Create a separate open-only NLL fixture. Never include it in generation packages."""
from pathlib import Path
import json
import sys
from prefixes import tokenizer, tokhash, digest, render


def prepare(tokenizer_path, open_dir, target):
    lock = json.loads(Path(__file__).with_name('quality.lock.json').read_bytes())['open']
    def read(name):
        raw = (open_dir/name).read_bytes()
        if digest(raw)!=lock[name]:
            raise ValueError('open fixture SHA '+name)
        return [json.loads(line) for line in raw.splitlines()]

    tok = tokenizer(tokenizer_path)
    rows = []
    for req, prompt, label in zip(read('requests.jsonl'),read('prompts.jsonl'),read('labels.jsonl'),strict=True):
        name = req['case_id']
        if not (name==prompt['id']==label['id'] and name.startswith('open-')):
            raise ValueError('open binding')
        text = label['reference'] if label['domain']=='sql' else label['expected']
        answer = tok.encode(text, add_special_tokens=False).ids
        context = req['input_ids']
        combined = tok.encode(render(prompt['prompt'])+text, add_special_tokens=False).ids
        if not answer or set(answer)&{248044,248046} or context+answer!=combined or tokhash(context)!=req['input_sha256']:
            raise ValueError('token boundary '+name)
        rows.append(dict(case_id=name, input_sha256=req['input_sha256'], target_ids=answer,
                         target_sha256=tokhash(answer), combined_sha256=tokhash(combined)))
    if len(rows)!=9:
        raise ValueError('open count')
    payload = b''.join((json.dumps(r,sort_keys=True)+'\n').encode() for r in rows)
    with target.open('xb') as f:
        f.write(payload)
    print(digest(payload),[len(r['target_ids']) for r in rows])


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
