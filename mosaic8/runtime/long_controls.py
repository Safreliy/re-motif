"""Validate dev-only long-context controls from stored top-50 results."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from mosaic8.search.compare import inspect
from mosaic8.search.evaluate import read


def audit(path, data, plan):
    roles = dict(primary='primary',random='matched_control',lora='lora_control')
    selected = {(r['map_domain'],r['role']):r for r in plan['variants'] if r['role'] in roles.values()}
    output = {}
    with tarfile.open(path) as t:
        def get(name):
            return t.extractfile('stress_final/'+name).read()
        for domain in ('pg','fiqa'):
            source = data/domain/'dev.jsonl'
            queries = read(source)
            base = json.loads(get('base/'+domain+'.long.json'))
            if base['queries_sha256']!=hashlib.sha256(source.read_bytes()).hexdigest() or base['map_sha256']:
                raise ValueError('base dev data')
            groups = {'base':['base']}
            for name,role in roles.items():
                variant = selected[domain,role]
                groups[name] = []
                for seed in variant['seeds']:
                    tag = name+str(seed)
                    item = json.loads(get(tag+'/'+domain+'.long.json'))
                    if any(item[k]!=base[k] for k in ('index_sha256','queries_sha256','code_sha256','domain')):
                        raise ValueError(tag+' differs in data, code or index')
                    hashes = [h for file,h in variant['sha256'].items() if file.endswith(f'.{seed}.pt')]
                    if hashes!=[item['map_sha256']]:
                        raise ValueError(tag+' uses a different adapter')
                    groups[name].append(tag)
            for mode,settings in base['runs'].items():
                ranked = {}
                for name,tags in groups.items():
                    ranked[name] = []
                    for tag in tags:
                        contents = get(f'{tag}/{domain}.{mode}.jsonl')
                        record = json.loads(get(tag+'/'+domain+'.long.json'))['runs'][mode]
                        if hashlib.sha256(contents).hexdigest()!=record['ranks_sha256']:
                            raise ValueError('corrupt ranks')
                        ranked[name].append(list(map(json.loads,contents.splitlines())))
                contrast = {name:inspect(queries,ranked['base'],candidates,examples=0)
                            for name,candidates in ranked.items() if name!='base'}
                output[domain+'.'+mode] = dict(truncated=settings['truncated'],mean_tokens=settings['mean_tokens'],
                                               contrasts=contrast)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data'))
    p.add_argument('--plan',type=Path,default=Path('mosaic8/train/plans/ce_selection.json'))
    p.add_argument('--archive',type=Path,default=Path('mosaic8/results/stress_final.tar.gz'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=audit(args.archive,args.data,json.loads(args.plan.read_text(encoding='utf8')))
    args.out.write_text(json.dumps(result,indent=2),encoding='utf8')
