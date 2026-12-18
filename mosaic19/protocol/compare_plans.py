"""Paired dev comparison of two plans in one verified network log.

The KL difference is KL(teacher || candidate) minus KL(teacher || reference).
No direct pairwise KL between compressed models is inferred.
"""
import argparse
import json
from pathlib import Path

from .bootstrap import paired
from .verify_network import verify, require


def compare(path, reference, candidate):
    require(reference != candidate,'identical plans')
    verified = verify(path)
    log = json.loads(path.read_bytes())
    result = dict(reference=reference,candidate=candidate)
    for key,n in [('pilot',17),('prose',4)]:
        require(len(verified[key]['ids'])==n,'expected all dev documents')
        rows = log['rows'] if key=='pilot' else log[key]['rows']
        pairs = []
        for r in rows:
            a,b = (r['metrics'][name] for name in (reference,candidate))
            pairs.append(dict(id=r['id'],domain=r['domain'],targets=a['targets'],
                              nll_t=a['nll'],nll_s=b['nll'],
                              kl_sum_t=a['kl_sum'],kl_sum_s=b['kl_sum'],
                              correct_t=a['correct'],correct_s=b['correct']))
        result[key] = paired(pairs)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('log',type=Path)
    parser.add_argument('reference')
    parser.add_argument('candidate')
    args = parser.parse_args()
    print(json.dumps(compare(args.log,args.reference,args.candidate),indent=2,allow_nan=False))
