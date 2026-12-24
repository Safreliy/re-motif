"""Rebuild ABC route exposure using immutable local Git objects."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .secondary import digest, read
from .exposure import summarize
from .ledger import audit


def verify(seed, frozen, ref):
    folder = f'main-abc-{seed}'
    name = f'full-{seed}.jsonl'
    with TemporaryDirectory() as tmp:
        log = Path(tmp)/name
        log.write_bytes(read(ref+folder+'/'+name))
        if seed >= 28:
            def fetch(file):
                return read(ref+folder+'/'+file)
            receipt = fetch('gpu.receipt.json')
            job = fetch('job.json')
            gpu = json.loads(receipt)
            assert gpu['manifest_sha256']==digest(job)
            assert gpu['argv']==json.loads(job)['argv']
            log.with_name('gpu.receipt.json').write_bytes(receipt)
            copy = json.loads(read(ref+'byte-lm-prefetch/'+folder+'.json'))
            assert copy['job']==folder and copy['gpu_receipt_sha256']==digest(receipt)
            checkpoint = copy['checkpoint_sha256']
        else:
            prior = json.loads(Path(__file__).with_name(f'series{seed}.json').read_text())['runs'][folder]
            assert prior['log_sha']==digest(log.read_bytes())
            checkpoint = prior['checkpoint_sha']
        row = summarize(log,frozen)
        assert row['checkpoint_sha']==checkpoint and row['seed']==seed
        assert row['unseen']==0 and row['min_hits']>0
        assert abs(30*sum(w['mean_route_fraction'] for w in row['waves'])-row['selection_frequency'])<1e-10
        detail = audit(log,json.loads(frozen.read_text()))
        consumers = []
        for layer in row['layers']:
            i = layer['layer']
            for c,count in enumerate(layer['consumer_counts']):
                if not count:
                    continue
                edges = [e for e in detail['edges'] if (e['layer'],e['consumer'])==(i,c)]
                groups = sorted(e['group'] for e in edges)
                assert len(set(groups))==len(groups)==count
                hits, = {e['cal_tokens'] for e in edges}
                consumers.append((seed,i,c,' '.join(map(str,groups)),count,hits,hits*count))
        assert len(consumers)==row['consumers']
        assert sum(c[4] for c in consumers)==120
        assert sum(c[6] for c in consumers)==row['selection_frequency']*detail['cal_bytes']
        return row,consumers


if __name__=='__main__':
    refs = ['2f4c9ed:mosaic26/b/main/']*3 + ['507c497:mosaic26/e/metrics/', 'ecc3fbc:mosaic26/e/metrics/']
    results = [verify(seed,Path(sys.argv[1]),ref) for seed,ref in enumerate(refs,25)]
    rows = [row for row,_ in results]
    assert all(r['config']==rows[0]['config'] for r in rows)
    assert len({r['checkpoint_sha'] for r in rows})==len(rows)
    if len(sys.argv)==3:
        with Path(sys.argv[2]).open('w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(['seed','layer','consumer','groups','edges','route_hits','edge_hits'])
            for _,consumers in results:
                writer.writerows(consumers)
    print(json.dumps(rows,separators=(',',':'),allow_nan=False))
