"""Cross-check the isolated test rerun against original archived ranks and fingerprints."""
from collections import Counter
from pathlib import Path

from .bank import read
from .paired import digest, rows
from .telemetry import integrate, series
from .speed import expect


def verify(directory, artifacts, rebuilt, lock, telemetry):
    first = read(directory / 'ce/official/swap.json')
    matrices = {Path(t['ranks']).with_suffix('.npy').name:t['embeddings_sha256']
                for s in first['runs'].values() for t in s['results'].values()}
    verified = read(artifacts/'verified.json')
    counts = Counter()
    for name, hashed in verified.items():
        path = Path(name)
        folder = path.parent.as_posix()
        if path.suffix == '.npy' and folder == 'ce/official':
            actual = matrices[path.name]
            counts['embeddings'] += 1
        elif path.suffix == '.jsonl':
            actual = digest(directory/path)
            counts[folder] += 1
        else:
            raise ValueError(name)
        if actual != hashed:
            raise ValueError('different replay result '+name)
    if counts != {'embeddings':220,'ce/official':220,'d_test':90,'posttest':9,'ab/b/switch/test':18}:
        raise ValueError(counts)
    cli = list(rows(artifacts/'V00_cli.log'))
    if [c['domain'] for c in cli]!=['pg','fiqa','pg'] or cli[0]!=cli[2]:
        raise ValueError('different CLI output')
    for row, key in zip(cli, ('ce/pg5r/both_contrast','ce/fiqa12/axes')):
        if (row['index_sha256'] != rebuilt[key]['costs'][0]['sha256']
                or row['map_sha256'] != lock['files'][key+'.81.pt']):
            raise ValueError('changed CLI index or map')
    power = series(telemetry/'power.csv',3)
    for data in rebuilt.values():
        for cost in data['costs']:
            proc = cost['energy']
            estimated = integrate(power,proc['start'],proc['end'])['joules']
            expect(estimated,proc['joules'],proc['job'])
    return {'counts':counts,'sha256':digest(artifacts/'verified.json'),
            'cli_top':[row['hits'][0]['id'] for row in cli], 'cli_return':True,
            'reindex_energy_checks':sum(len(d['costs']) for d in rebuilt.values())}
