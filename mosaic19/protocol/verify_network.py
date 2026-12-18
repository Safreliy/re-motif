"""Verify logged text metrics against frozen document manifests and original dev token digests."""
import argparse
import json
import math
from pathlib import Path
from .verify_selection import require
from .bootstrap import paired
from .pair_sql import paired_sql


def verify(path,split='dev',fallback=None,paired_kl=False):
    def auxiliary(name):
        f = path.parent/name
        if fallback and not f.exists():
            f = fallback/name
        return json.loads(f.read_bytes())
    d = json.loads(path.read_bytes())
    root = Path(__file__).parent
    sequences = {s['doc']:s for s in json.loads((root/'ops_sequences.json').read_bytes())}
    audit = auxiliary('audit_L00.json')
    require(d['tokenizer']==audit['tokenizer'],'tokenizer SHA')
    out = {}
    for name,part in [('pilot',d),('prose',d.get('prose'))]:
        if part is None:
            continue
        manifest = json.loads((root/(name+'.json')).read_bytes())
        require(part['data']==manifest['files'][split]['sha256'],'corpus SHA')
        expected = {r['id']:r['domain'] for r in manifest['docs'] if r['split']==split}
        rows = part['rows']
        ids = [r['id'] for r in rows]
        require(len(set(ids))==len(ids)>0 and all(i in expected for i in ids),'document IDs')
        for row in rows:
            i = row['id']
            require(row['domain']==expected[i],'domain')
            if split=='dev':
                require(row['token_sha256']==sequences[i]['token_sha_i32'],'token digest')
                require(row['metrics']['teacher']['targets']==sequences[i]['n']-1,'mask')
            require(set(row['metrics'])==set(part['summary']),'missing scores')
        results = {}
        for k,summary in part['summary'].items():
            def total(field):
                return math.fsum(r['metrics'][k][field] for r in rows)
            n = total('targets')
            require(n==summary['targets'] and n>0,'targets')
            ppl = math.exp(total('nll')/n)
            kl = total('kl_sum')/n
            accuracy = total('correct')/n
            for field,v in [('ppl',ppl),('kl',kl),('accuracy',accuracy)]:
                require(math.isclose(v,summary[field],rel_tol=1e-8,abs_tol=1e-10),field)
            result = dict(targets=int(n),ppl=ppl,kl=kl,accuracy=accuracy)
            if k!='teacher':
                pairs = []
                for r in rows:
                    t = r['metrics']['teacher']
                    s = r['metrics'][k]
                    require(s['targets']==t['targets'],'paired targets')
                    pairs.append(dict(id=r['id'],domain=r['domain'],targets=t['targets'],
                                      nll_t=t['nll'],nll_s=s['nll'],correct_t=t['correct'],correct_s=s['correct']))
                    if paired_kl:
                        pairs[-1].update(kl_sum_t=t['kl_sum'],kl_sum_s=s['kl_sum'])
                result['paired'] = paired(pairs)
            else:
                require(kl==0,'identity')
            results[k] = result
        out[name] = dict(ids=ids,metrics=results)
    if 'sql' in d:
        manifest = auxiliary('sql_'+split+'.json')
        out['sql'] = {k:paired_sql(manifest,d['sql']['teacher'],v) for k,v in d['sql'].items()}
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('file',type=Path)
    parser.add_argument('--split',default='dev',choices=['dev','test'])
    args = parser.parse_args()
    print(json.dumps(verify(args.file,args.split),indent=2,allow_nan=False))
