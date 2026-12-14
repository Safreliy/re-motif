"""Check confirmation coverage, recompute matched-scale explanatory contrasts."""
import json
from pathlib import Path

from .audit import summarize
from .stats import paired


def contrast(root):
    rows = root/'raw/confirm/metrics.jsonl'
    groups = summarize([rows])
    freeze = json.loads((root/'freeze.json').read_text())
    expected = set()
    for config in freeze['configs']:
        geometry, address = config['geometry'],config['address']
        methods = dict(transfer=config['transfer'])
        if config['role'] != 'ablation':
            methods.update(random=config['random'], matched=config['matched'],
                           rms=config['transfer'], shuffle=config['transfer'], joint=config['transfer'])
        if geometry in ('B','dilate') and address=='tile':
            methods['independent']=1.
        if geometry=='B' and address=='tile':
            methods['mlp']=1.
        for w,l in freeze['sizes']:
            for family in ('local','remote'):
                for method,scale in methods.items():
                    expected.add(('test',geometry,address,config['k'],w,l,method,scale,family))
    actual = {tuple(g[k] for k in ('phase','geometry','address','k','W','L','method','scale','family'))
              for g in groups}
    assert actual==expected, (expected-actual,actual-expected)
    assert len(groups)==156
    lookup = {}
    for r in map(json.loads,rows.read_text().splitlines()):
        name = (r['W'],r['L'],r['family'],r['geometry'],r['address'],r['method'])
        lookup.setdefault(name,{})[r['bank_seed'],r['program_id']]=r['nmse']
    result = []
    for w,l in freeze['sizes']:
        for family in ('local','remote'):
            def grid(geometry,address='tile',method='transfer'):
                data = lookup[w,l,family,geometry,address,method]
                return [[data[i,j] for j in sorted({p for _,p in data})] for i in freeze['bank_seeds']]

            def same(g,a):
                matched = (g=='B')==(a=='tile')
                return grid(g,a,'matched' if matched else 'transfer')

            def compare(title,control,new):
                return dict(comparison=title, **paired(control,new))

            out = []
            for a in ('tile','row','edge'):
                out.append(compare('B → dilate '+a,same('B',a),same('dilate',a)))
            retained = {}
            for g in ('B','dilate'):
                tile,row,edge = (same(g,a) for a in ('tile','row','edge'))
                dr = compare(g+' tile → row',tile,row)
                de = compare(g+' tile → edge',tile,edge)
                out.extend([dr,de])
                retained[g] = dr['delta']/de['delta'] if de['delta']>0 else None
            out.append(compare('deep → stages',grid('deep'),grid('stages')))
            for form in ('deep','stages'):
                out.append(compare('B → '+form,same('B','tile'),grid(form)))
            for m in ('rms','shuffle','joint'):
                out.append(compare('dilate row '+m+' → transfer',grid('dilate','row',m),grid('dilate','row')))
            result.append(dict(W=w,L=l,family=family,retained=retained,contrasts=out))
    return result


if __name__=='__main__':
    path = Path('docs/mosaic2')
    (path/'audit_contrasts.json').write_text(json.dumps(contrast(path),indent=2,ensure_ascii=False)+'\n')
