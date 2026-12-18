"""Compare assignment coverage on calibration and dev, keeping quantities distinct."""
import csv
import json
import statistics
import sys
from pathlib import Path
from .domains import table


def summary(root):
    cal = list(table(root))
    ablate = json.loads((root/'network_ablate.json').read_text())
    network = json.loads((root/'network_full176.json').read_text())
    assert len(ablate['sha256'])==40
    for path,digest in ablate['sha256'].items():
        assert network['sha256'][path]==digest
    for group in ('t4','t4extra','prose','tech17','all21'):
        rows = [r for r in cal if r['group']==group]
        assert len(rows)==40
        yield dict(split='calibration',group=group,model='teacher',
                   outside=sum(r['assignments']-r['kept'] for r in rows),
                   total=sum(r['assignments'] for r in rows),
                   share=statistics.mean(1-r['coverage'] for r in rows),
                   energy_share=statistics.mean(1-r['energy_coverage'] for r in rows),p_share=None)
    for group,n in [('tech',17),('prose',4)]:
        def tokens(d):
            part = d if group=='tech' else d['prose']
            return {r['id']:r['token_sha256'] for r in part['rows']}
        assert len(tokens(ablate))==n and tokens(ablate)==tokens(network)
        for model in ('teacher','bank40'):
            rows = [r for r in ablate['routes'] if r['model']==model and r['group']==group]
            assert sorted(r['layer'] for r in rows)==list(range(40))
            assert all(r['routes']==2048*n for r in rows)
            yield dict(split='dev',group=group,model=model,
                       outside=sum(r['excluded'] for r in rows),total=sum(r['routes'] for r in rows),
                       share=statistics.mean(r['excluded']/r['routes'] for r in rows),
                       energy_share=None,p_share=statistics.mean(r['excluded_mass']/r['mass'] for r in rows))


if __name__=='__main__':
    data = list(summary(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(data)
