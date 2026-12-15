"""Derive all home-domain document rebuilds from the selected C/E plans."""
import argparse
import json
from pathlib import Path


def plan(ce, output='rebuild', rebuilt_root='cache/test-rebuilt'):
    result = dict(variants=[], commands=[], jobs=[])
    groups = set()
    for variant in ce['variants']:
        role = variant['role']
        if role not in {'primary', 'lora_control'}:
            continue
        domain = variant['map_domain']
        if (role, domain) in groups:
            raise ValueError('multiple primary maps or LoRA controls')
        groups.add((role, domain))
        seeds = variant['seeds']
        if sorted(seeds) != [81, 82, 83]:
            raise ValueError('incomplete primary seed set')
        maps = []
        for seed in seeds:
            options = [p for p in variant['inputs'] if p.endswith(f'.{seed}.pt')]
            if len(options) != 1:
                raise ValueError(f'cannot resolve seed {seed} in {options}')
            path = options[0]
            maps.append(path)
            args = ['-m', 'mosaic8.search.reindex', '--map', path,
                    '--domain', domain, '--out', f"{output}/{variant['id']}",
                    '--splits', 'test', '--rebuilt-root', rebuilt_root]
            job = dict(id=f"rebuild_{variant['id']}_{seed}", seed=seed,
                       source=variant['id'], domain=domain, argv=args)
            result['jobs'].append(job)
            result['commands'].append('python '+' '.join(args))
        result['variants'].append(dict(
            id='rebuild_'+variant['id'], domains=[domain], seeds=seeds,
            role='reindex', source=variant['id'], source_role=role,
            comparison='Re-encode all documents with the same map. Compare with fixed BGE using one identical matrix of queries.',
            inputs=maps+['mosaic8/search/reindex.py', 'mosaic8/runtime/encode.py'],
            sha256={k:variant['sha256'][k] for k in maps}))
    if groups != {(r,d) for r in ('primary','lora_control') for d in ('pg','fiqa')}:
        raise ValueError('missing primary or LoRA control')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ce', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    derived = plan(json.loads(args.ce.read_text(encoding='utf8')))
    with args.out.open('x', encoding='utf8') as out:
        json.dump(derived, out, ensure_ascii=False, indent=2)
