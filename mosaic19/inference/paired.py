"""Compare measured dev NLL and SQL only for identical requests."""
import csv
import json
import math
from pathlib import Path
import sys
from .network_audit import latest,logs as log_files,resolve


def score(rows):
    n = sum(r['targets'] for r in rows)
    return math.exp(sum(r['nll'] for r in rows)/n),sum(r['correct'] for r in rows)/n


def compare(*roots):
    ref = json.loads(resolve(roots,'network_full176.json').read_bytes())
    sql = ref['sql']
    logs = {}
    for path in log_files(roots):
        events = latest(path)
        if not events or events[0]['args']['depth']!=40:
            continue
        for r in events:
            if r['event']=='sql':
                sql[path.stem] = r
            if r['event']=='total':
                logs[path.stem,r['corpus']] = [d for d in events if d['event']=='dev' and d['corpus']==r['corpus']]
    for corpus,data in [('pilot',ref),('prose',ref['prose'])]:
        source = data['rows']
        scores = {}
        for name,summary in data['summary'].items():
            rows = [r['metrics'][name] for r in source]
            scores[name] = score(rows)
            assert math.isclose(scores[name][0],summary['ppl'])
            assert math.isclose(scores[name][1],summary['accuracy'])
        for (name,c),rows in logs.items():
            if c!=corpus or len(rows)!=len(source):
                continue
            for a,b in zip(source,rows):
                assert (a['id'],a['token_sha256'],a['metrics']['teacher']['targets'])==(b['id'],b['token_sha256'],b['targets'])
            scores[name] = score(rows)
        for name,(ppl,acc) in scores.items():
            correct = None
            if name in sql:
                items = sql[name]['rows']
                assert len(items)==len(sql['teacher']['rows'])
                for a,b in zip(items,sql['teacher']['rows']):
                    assert all(a[k]==b[k] for k in ('id','token_sha256','db_sha256','gold'))
                correct = sum(r['correct'] for r in items)
                assert correct==sql[name]['correct']
            yield dict(model=name,corpus=corpus,docs=len(source),ppl=ppl,
                       growth_pct=100*(ppl/scores['teacher'][0]-1),accuracy=acc,
                       delta_pp=100*(acc-scores['teacher'][1]),sql_correct=correct)


if __name__=='__main__':
    rows=list(compare(*map(Path,sys.argv[1:])))
    writer=csv.DictWriter(sys.stdout,rows[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
