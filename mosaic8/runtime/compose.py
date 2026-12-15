"""Compose predeclared inputs, preserving each series' evaluation commands and roles."""
import argparse
import json
from pathlib import Path

from .freeze import fingerprint

ADDENDUM='0d1b4daa0bf39bf2d8816aaddf989ba0e0770d72b8f884e6441c1a27bd39c477'


def compose(parts):
    variants, sections, seen = [], {}, set()
    for path in parts:
        block = json.loads(path.read_text(encoding='utf-8-sig'))
        for variant in block.pop('variants'):
            if variant['id'] in seen:
                raise ValueError('repeated variant '+variant['id'])
            seen.add(variant['id'])
            variant.setdefault('seeds', [])
            variant.setdefault('role', 'baseline' if variant['id']=='bm25' else 'exploratory')
            for k,v in variant.get('sha256',{}).items():
                if k not in variant['inputs'] or fingerprint(k)!=v:
                    raise ValueError('unmatched artifact '+k)
            variants.append(variant)
        if path.stem in sections:
            raise ValueError('repeated section '+path.stem)
        sections[path.stem]=block
    if fingerprint('ADDENDUM.md')!=ADDENDUM:
        raise ValueError('secondary hypotheses changed')
    return dict(variants=variants, sections=sections,
                additional=['ADDENDUM.md',*[p.as_posix() for p in parts]],
                addendum_sha256=ADDENDUM, run='v89f',
                metric_protocol=dict(primary='nDCG@10',secondary='Recall@50',
                    pg_reduce='max per page',query_tokens=96,document_tokens=256,
                    encoder='FP16 SDPA / CLS float32 L2'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('parts',type=Path,nargs='+')
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    plan=compose(args.parts)
    with args.out.open('x',encoding='utf8') as f:
        json.dump(plan,f,ensure_ascii=False,indent=2)
    print(args.out,len(plan['variants']))

if __name__=='__main__':
    main()
