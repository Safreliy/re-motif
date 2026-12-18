"""Verify the pre-inference Spider task selection from metadata only."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys

from .sql import sha


def audit(root):
    manifest = json.loads((root/'sql_dev.json').read_bytes())
    files = json.loads((root/'spider.json').read_bytes())['files']
    assert set(files)=={'train','calibration','dev','test'}
    for x,y in combinations(files.values(),2):
        assert not set(x['dbs']).intersection(y['dbs'])
    assert manifest['source']==files['dev']['sha256']
    assert manifest['script'] in (sha(Path(__file__).with_name('sql.py').read_bytes()),
        '3ec1236eb686554c1af9ddf9c0229a847edc52571ac173e784565125dbacd691')
    tasks = manifest['tasks']
    n = len(tasks)
    for k in ['id','prompt_sha256','token_sha256']:
        assert len({d[k] for d in tasks})==n
    dbs = {d['db_sha256'] for d in tasks}
    assert dbs.issubset({sha(db) for db in files['dev']['dbs']})
    assert 4<=n<=24 and Counter(d['gold'] for d in tasks)==Counter({i:n//4 for i in range(4)})
    assert all(d['choices']==[357,417,351,414] and 0<d['length']<=256 for d in tasks)
    lens = [d['length'] for d in tasks]
    print(n,len(dbs),sum(lens),min(lens),max(lens),sha((root/'sql_dev.json').read_bytes()))


if __name__=='__main__':
    audit(Path(sys.argv[1]))
