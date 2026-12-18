"""Validate packed GPU logs against one teacher and emit paired dev PPL."""
import csv
import hashlib
import json
import sys
from pathlib import Path
from .pair_inference import compare, require


def table(base, update):
    def read(name):
        return (update/name if (update/name).exists() else base/name).read_bytes()

    def local(name):
        return json.loads(Path(__file__).with_name(name+'.json').read_bytes())

    raw = read('network_full176.json')
    require(hashlib.sha256(raw).hexdigest()==local('verified_full176')['network_sha256'],'teacher')
    teacher = json.loads(raw)
    seq = {r['doc']:r for r in local('ops_sequences')}
    for tag in ['q214','chosenple1','dp6ple1','b7ple1','mix96']:
        saved = local('verified_gpu' if tag in ('q214','chosenple1') else 'verified_'+tag)
        raw = read(f'infer_{tag}.jsonl')
        require(hashlib.sha256(raw).hexdigest()==saved[tag]['sha256'],'log SHA')
        events = [json.loads(line) for line in raw.splitlines()]
        dev = [e for e in events if e['event']=='dev']
        require(len(dev)==len(seq)==len({r['id'] for r in dev})==21,'coverage')
        for r in dev:
            s = seq[r['id']]
            require(r['token_sha256']==s['token_sha_i32'] and r['targets']==s['n']-1==255,'input/mask')
        for corpus,result in compare(teacher,events).items():
            name = 'technical' if corpus=='pilot' else 'prose'
            a = result['point']
            lo,hi = result['ci95']['growth_pct']
            yield [tag,saved[tag]['pid'],name,result['documents'],result['targets'],
                   a['ppl_t'],a['ppl_s'],a['growth_pct'],lo,hi]


if __name__=='__main__':
    rows = list(table(Path(sys.argv[1]),Path(sys.argv[2])))
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('run pid dev docs targets teacher_ppl ppl growth_pct lo95_pct hi95_pct'.split())
    writer.writerows(rows)
