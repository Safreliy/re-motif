"""Check the externally published lock against references collected on dev.

No test labels are needed. A preview is always incomplete. Passing validation
only means the supplied manifest matches this checklist, not permission to
join labels. The operator independently verifies actual file contents.
"""
import argparse
import hashlib
import json
from pathlib import Path

from .bank import read
from .confirmatory import lock_record
from .paired import digest

HERE = Path(__file__).parent
REFERENCES = HERE / 'results' / 'anchors.json'


def object_sha(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(raw.encode('utf8')).hexdigest()


def plan_anchors(plan):
    block = read(plan)
    variants = {}
    for v in block.pop('variants'):
        v.setdefault('seeds', [])
        v.setdefault('role', 'baseline' if v['id'] == 'bm25' else 'exploratory')
        variants[v['id']] = object_sha(v)
    return dict(file=digest(plan), section=object_sha(block), variants=variants)


def references(manifest, b3, swap, plans):
    """Pin already collected evidence independently of a final frozen.json."""
    anchors = dict(data={}, indexes={}, b3={}, matched={}, plans={})
    for domain, parts in read(manifest).items():
        for name, record in parts.items():
            anchors['data'][f'data/{domain}/{name}.jsonl'] = record['sha256']
    choice = read(b3)
    if digest(b3) != '739a971e73fa98ca992499b154049b691f79307627fee8ac75cdb8d8ae0fd6d3':
        raise ValueError('B3 selection differs from addendum')
    for domain, record in choice['indices'].items():
        if anchors['data'][f'data/{domain}/docs.jsonl'] != record['docs']:
            raise ValueError('inconsistent B3 corpus')
        anchors['indexes'][f'cache/{domain}/docs.npy'] = record['index']
    group = anchors['b3']
    group['ab/b/switch/selection.json'] = digest(b3)
    group['ab/b/switch/deploy/bank.pt'] = choice['bank_sha256']
    group['ab/b/order.npy'] = choice['order_sha256']
    for key, record in choice['maps'].items():
        group['ab/b/switch/maps/' + record['file']] = record['sha256']
        prefix = '' if key == 'fixed' else 'discrete' + key + '_0/'
        group['ab/b/' + prefix + 'maps/activity_response_5.json'] = record['source']
    for run in read(swap)['runs'].values():
        if run.get('path') and run['stem'] in ('both_contrast', 'random_gain_contrast'):
            key = run['path'].replace('\\', '/')
            expected = anchors['matched'].setdefault(key, run['map_sha256'])
            if run['sha256'] != expected or run['map_sha256'] != expected:
                raise ValueError('inconsistent crossover hash')
    if len(anchors['matched']) != 12:
        raise ValueError('incomplete two-domain crossover')
    for plan in plans:
        anchors['plans'][plan.stem] = plan_anchors(plan)
    return anchors


def inspect(frozen, anchors, preview=False):
    files = frozen['files']
    variants = {v['id']: v for v in frozen['variants']}
    required = dict(primary='nDCG@10', secondary='Recall@50', query_tokens=96,
                    document_tokens=256, pg_reduce='max per page', encoder='FP16 SDPA / CLS float32 L2')
    errors, absent, checked = [], [], {}
    if frozen['metric_protocol'] != required:
        errors.append('retrieval settings differ')
    if frozen['base_files'].get('pytorch_model.bin') != 'b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38':
        errors.append('base checkpoint hash differs from initial inventory')
    for name in files:
        if 'test.labeled' in name or name.endswith('pg-qrels.jsonl') or name.endswith('qrels/test.tsv'):
            errors.append('unexpected label file ' + name)
    for variant in variants.values():
        if not variant['comparison'] or not set(variant['domains']) <= {'pg', 'fiqa'} or not variant['domains']:
            errors.append('undefined comparison ' + variant['id'])
        for path, sha in variant.get('sha256', {}).items():
            if path not in variant['inputs'] or sha != files.get(path):
                errors.append('unmatched input ' + path)
    for group in ('data', 'indexes', 'b3', 'matched'):
        checked[group] = 0
        for name, sha in anchors[group].items():
            if name not in files:
                absent.append(name)
            elif files[name] != sha:
                errors.append('changed ' + name)
            else:
                checked[group] += 1
    for name, ref in anchors['plans'].items():
        if name not in frozen['sections']:
            absent.append(name)
            continue
        if object_sha(frozen['sections'][name]) != ref['section']:
            errors.append('changed section ' + name)
        if ref['file'] not in files.values():
            errors.append('changed plan ' + name)
        for vid, expected in ref['variants'].items():
            if vid not in variants or object_sha(variants[vid]) != expected:
                errors.append('missing or changed variant ' + vid)
    expected_ids = {key for ref in anchors['plans'].values() for key in ref['variants']}
    if not preview and variants.keys() != expected_ids:
        errors.append('unexpected or missing variant IDs')
    extra = set(frozen['sections']) - set(anchors['plans'])
    if not preview and extra:
        errors.append('unreviewed plans ' + ','.join(sorted(extra)))
    required_plans = {'b3_selection', 'b3_shuffle', 'search_selection', 'ce_selection', 'rebuild_selection'}
    if not preview and not required_plans <= set(frozen['sections']):
        errors.append('incomplete B3, search, C/E or reindex plan')
    if not preview and len(frozen['sections']) < 6:
        errors.append('D plan required')
    if errors or (absent and not preview):
        raise ValueError(dict(errors=errors, missing=absent))
    return dict(preview=preview, checked=checked, absent=absent,
                sections=sorted(frozen['sections']), unreviewed=sorted(extra),
                inputs=len(files), variants=len(variants), created_utc=frozen['created_utc'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lock', type=Path)
    approval = parser.add_mutually_exclusive_group(required=True)
    approval.add_argument('--preview', action='store_true')
    approval.add_argument('--published-sha')
    args = parser.parse_args()
    expected = digest(args.lock) if args.preview else args.published_sha
    f = lock_record(args.lock, expected)
    print(json.dumps(dict(sha256=expected, **inspect(f, read(REFERENCES), args.preview)), indent=2))
