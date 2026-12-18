"""Pinned #5295 minimax selection on paired exact-PLE dev runs."""
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
from domain_audit import audit


def choose(root):
    meta = audit(root,include_m12=True)
    def read(filename):
        return json.loads((root/filename).read_bytes(),parse_float=Decimal)
    base = read('network_domain.json')
    trial = read('network_m12.json')
    scores,results = {},{}
    for name,run in [('m8',base),('m12',trial)]:
        row = meta[name]
        manifest = run['domain_plans'][name]
        assert manifest['plan_sha256']==row['sha256']
        assert manifest['metadata_sha256']==hashlib.sha256((root/f'dp_calibration_{name}.json').read_bytes()).hexdigest()
        assert manifest['payload']==row['bytes'] and manifest['docs']==row['docs']
        assert run['data']==base['data'] and run['tokenizer']==base['tokenizer']
        if name=='m12':
            assert run['source_sha256']==hashlib.sha256((root/'network_domain.json').read_bytes()).hexdigest()
        out = dict(bytes=row['bytes'],sha256=row['sha256'])
        deltas = []
        for domain,ref,data,start,n in [('technical',base,run,300000,17),
                                      ('books',base['prose'],run['prose'],350000,4)]:
            assert len(ref['rows'])==len(data['rows'])==n
            total = Fraction(0)
            for i,(a,b) in enumerate(zip(ref['rows'],data['rows'])):
                assert a['id']==b['id']==start+i and a['token_sha256']==b['token_sha256']
                teacher = a['metrics']['teacher']
                assert teacher==b['metrics']['teacher']
                model = b['metrics'][name]
                assert model['targets']==teacher['targets']==255
                total += Fraction(model['nll'])-Fraction(teacher['nll'])
            delta = total/(255*n)
            deltas.append(delta)
            with localcontext() as ctx:
                ctx.prec = 40
                out[domain] = str((Decimal(delta.numerator)/delta.denominator).exp())
        results[name] = out
        if 3*row['bytes']<=40*805502976:
            scores[name] = max(deltas)
    assert scores
    return dict(selected=min(scores,key=lambda k:(scores[k],k!='m8')),plans=results)


if __name__=='__main__':
    print(json.dumps(choose(Path(sys.argv[1])),indent=2))
