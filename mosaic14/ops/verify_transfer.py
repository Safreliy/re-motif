"""Check each sealed file against the hash printed on the GPU after commit."""
from pathlib import Path
import hashlib
import json
import math

RAW=Path(__file__).resolve().parents[1]/'raw'


def read(path):
    return json.loads(path.read_bytes())


def verify():
    records=[x.split() for x in (RAW/'reveal.log').read_text().splitlines() if x.strip()]
    locked=read(RAW/'freeze.json')['runs']
    freeze=hashlib.sha256((RAW/'freeze.json').read_bytes()).hexdigest()
    assert len(records)==len(locked)==138
    assert (RAW/'reveal.rc').read_text().strip()=='0'
    expected=[d['n_tokens'] for d in read(RAW/'seal'/'manifest2.json')['docs']]
    assert len(expected)==128
    files={}
    for entry,(name,remote_sha) in zip(locked,records):
        path=RAW/name/'sealed.jsonl'
        body=path.read_bytes()
        assert len(body.splitlines())==1 and name==entry['name']
        assert hashlib.sha256(body).hexdigest()==remote_sha, name
        record=json.loads(body)
        assert record['freeze_sha256']==freeze and all(record[k]==v for k,v in entry.items())
        assert [d['n_tokens'] for d in record['docs']]==expected
        assert sum(expected)==record['n_tokens']
        nll=math.fsum(d['nll_sum'] for d in record['docs'])
        assert math.isclose(nll,record['nll_sum'],rel_tol=1e-12)
        assert math.isclose(math.exp(nll/sum(expected)),record['ppl'],rel_tol=1e-12)
        files[name]=remote_sha
    assert len(files)==len(list(RAW.glob('*/sealed.jsonl')))==138
    return dict(freeze_sha256=freeze,verified_files=len(files),targets_per_run=sum(expected),files=files)


if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
