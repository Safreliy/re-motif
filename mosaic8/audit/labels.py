"""Audit joined judgments against blind text, prior commitments and official FiQA."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict, Counter

from .bank import read
from .paired import digest, rows
from .confirmatory import lock_record
from .registration import inspect, REFERENCES
from .splits import compare_splits, verify_fiqa


def audit(data, lock, archive, audit_pg):
    inspect(lock,read(REFERENCES))
    if digest(audit_pg) != lock['files']['mosaic8/data/pg-audit.json']:
        raise ValueError('changed PG label commitment')
    report = {}
    for domain in ('pg','fiqa'):
        root = data/domain
        parts = ('docs','train','dev','test') + (('train2','diag') if domain=='pg' else ())
        for part in parts:
            key = f'data/{domain}/{part}.jsonl'
            if digest(root / (part+'.jsonl')) != lock['files'][key]:
                raise ValueError('different file: '+key)
        query_path = root / 'test.labeled.jsonl'
        labels = list(rows(query_path))
        for raw, joined in zip(rows(root/'test.jsonl'),labels,strict=True):
            if 'pos' in raw or not joined['pos'] or joined != dict(raw,pos=joined['pos'],neg=[]):
                raise ValueError('unblinded text changed')
        docs = {r['page'] for r in rows(root/'docs.jsonl')}
        records = {part:list(rows(root / (part+'.jsonl'))) for part in ('train','dev')}
        records['test'] = labels
        if domain=='pg':
            records['diag']=list(rows(root/'diag.jsonl'))
        out = compare_splits(domain,records,docs)
        if out['problems']:
            raise ValueError(out['problems'])
        out['joined_sha256'] = digest(query_path)
        out['relevance_count'] = sum(len(q['pos']) for q in labels)
        if domain=='fiqa':
            verify_fiqa(archive,records)
            out['archive_sha256'] = digest(archive)
        else:
            by_topic = defaultdict(set)
            by_page = {}
            for q in labels:
                key = tuple(sorted(q['pos']))
                by_topic[(q['family'],key)].add(q['lang'])
                for page in key:
                    if by_page.setdefault(page,q['family'])!=q['family']:
                        raise ValueError('shared positive across independence units')
            if any(langs!={'ru','en'} for langs in by_topic.values()):
                raise ValueError('incomplete translations')
            sizes = Counter(q['family'] for q in labels)
            out['cluster_sizes'] = dict(sorted(sizes.items()))
            expanded = dict(records,train=list(rows(root/'train2.jsonl')))
            extension = compare_splits(domain,expanded,docs)
            if extension['problems']:
                raise ValueError(extension['problems'])
            out['expanded_train'] = extension['splits']['train']
            for group in ('train','dev','diag'):
                used = {d for q in expanded[group] for d in q['pos']+q.get('neg',[])}
                if used & by_page.keys():
                    raise ValueError('test positive in '+group)
            payload = ''.join(json.dumps(dict(id=q['id'],pos=q['pos']),ensure_ascii=False,
                                         separators=(',',':'))+'\n' for q in labels)
            out['labels_sha256'] = hashlib.sha256(payload.encode()).hexdigest()
            if out['labels_sha256']!=read(audit_pg)['qrels_sha']:
                raise ValueError('PG labels do not match prior digest')
        report[domain]=out
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('archive',type=Path)
    p.add_argument('lock',type=Path)
    p.add_argument('--published-sha',required=True)
    p.add_argument('--audit-pg',type=Path,default=Path('mosaic8/data/pg-audit.json'))
    a=p.parse_args()
    print(json.dumps(audit(a.data,lock_record(a.lock,a.published_sha),a.archive,a.audit_pg),indent=2))
