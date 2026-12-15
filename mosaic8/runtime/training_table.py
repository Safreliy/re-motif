"""Derive a navigable per-run table from the archived development summaries only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile


def training_table(folder):
    summaries = {}
    inventory = {}
    for path in sorted(folder.glob('*.tar.gz')):
        with tarfile.open(path) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name
                if name.endswith('.manifest.json'):
                    manifest = json.load(tar.extractfile(member))
                    for key, record in manifest.items():
                        if key not in inventory or record['included']:
                            inventory[key] = (path.name, record)
                if name.startswith(('ce/', 'lang/')) and name.endswith('/summary.json'):
                    item = json.load(tar.extractfile(member))
                    if not {'runs', 'args', 'n_train'} <= item.keys():
                        continue
                    if name in summaries and summaries[name][1] != item:
                        raise ValueError('ambiguous run: '+name)
                    summaries[name] = (path.name, item)
    for name, (archive, summary) in sorted(summaries.items()):
        config = summary['args']
        root = name.rsplit('/', 1)[0]
        for run, record in sorted(summary['runs'].items()):
            key = root+'/'+run+'.pt'
            location, meta = inventory[key]
            if meta['sha256'] != record['map_sha256'] or meta['bytes'] != record['map_bytes']:
                raise ValueError('map mismatch: '+key)
            ranking = root+'/'+run+'.dev.jsonl'
            rank_archive, ranked = inventory[ranking]
            if not ranked['included']:
                raise ValueError('missing ranks: '+ranking)
            yield dict(domain=config['domain'], run=root, method=record['method'],
                       grouping=record.get('grouping','contiguous'), seed=record['seed'],
                       n_train=summary['n_train'], n_dev=summary['n_dev'],
                       objective=config.get('objective','ce'), depth=config['depth'],
                       width=config['width'], steps=record['train_steps'],
                       trainable=record['n_trainable'], train_s=record['train_seconds'],
                       ndcg10=record['dev']['ndcg10'], recall50=record['dev']['recall50'],
                       map_bytes=meta['bytes'], map_path=key, map_sha256=meta['sha256'],
                       map_archive=location if meta['included'] else '',
                       rank_archive=rank_archive, rank_path=ranking, rank_sha256=ranked['sha256'],
                       summary_archive=archive, summary_path=name,
                       summary_sha256=inventory[name][1]['sha256'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    folder=parser.parse_args().folder
    rows=list(training_table(folder))
    if not rows:
        raise RuntimeError('No summaries')
    out=folder/'training_dev.csv'
    with out.open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),len({r['run'] for r in rows}),hashlib.sha256(out.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
