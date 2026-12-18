"""Review only finished four-layer cache probe attempts."""
import csv
import json
from pathlib import Path
import sys


def read(root,name):
    run = []
    for line in (root/f'infer_{name}.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['event']=='start':
            run = []
        run.append(row)
    assert run[-1]['event']=='partial' and len({r['pid'] for r in run})==1
    assert run[0]['args']['depth']==4
    return run


def rows(root):
    for suffix in ('','q1','q2'):
        run = read(root,'cache4'+suffix)
        args = run[0]['args']
        loaded = next(r for r in run if r['event']=='loaded')
        probe = next(r for r in run if r['event']=='cache_probe')
        assert probe['cache_tokens']==65
        row = dict(ple=args['ple'],pid=probe['pid'],cuda=loaded['registered_cuda'],
                   offloaded_ple=loaded['ple_cpu_bytes'],peak=max(r['peak_allocated'] for r in run),
                   peak_reserved=max(r['peak_reserved'] for r in run),
                   shared=probe['wddm']['shared'],dedicated=probe['wddm']['dedicated'],
                   cache65_gpu=probe['storage']['cuda:0'],cache65_cpu=probe['storage']['cpu'],
                   decode65=probe['decode_rel'])
        if suffix!='q2':
            diag = read(root,'diag4'+suffix)
            row['diag_pid'] = diag[0]['pid']
            for item in diag:
                if item['event']=='cache_detail':
                    assert item['seen']==129 and len(item['cpu'])==27
                    assert all(v['path'].endswith('.cumulative_length_linear') and
                               int(v['path'].split('.')[2])>=4 and v['nbytes']==8 for v in item['cpu'])
                if item['event']=='compare':
                    if item['case'] in ('short_same_length','same_length','future_reversed'):
                        assert item['rel_max']==0 and item['route_changes']==0
                    if item['layer']==3 and item['case'].startswith('chunk'):
                        key = item['case']+'_'+str(item['start'])
                        row[key+'_rel_max'] = item['rel_max']
                        row[key+'_route_changes'] = item['route_changes']
        yield row


if __name__=='__main__':
    data = list(rows(Path(sys.argv[1])))
    w = csv.DictWriter(sys.stdout,data[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
