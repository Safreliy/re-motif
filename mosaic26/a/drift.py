"""Descriptive rank changes on an already trained trajectory."""
import json
from pathlib import Path
import sys
from .ledger import audit


def drift(log,frozen):
    verified = audit(log,json.loads(frozen.read_text()))
    events = []
    for line in log.read_text().splitlines():
        obj = json.loads(line)
        if 'restart' in obj:
            events = [e for e in events if e['step']<=obj['restart']]
        if 'edit' in obj:
            events.append(obj['edit'])
    steps = sorted(set(e['step'] for e in events))
    per_stage = []
    for step in steps:
        rows = [e for e in events if e['step']==step]
        top = {e['layer']:set(sorted(range(48),key=lambda j:-e['scores'][j])[:e['target']])
               for e in rows}
        overlap = [sum(len(top[e['layer']].intersection(e['added']))
                       for e in events if e['step']==early) for early in steps if early<=step]
        per_stage.append(dict(step=step,count=sum(len(e['active']) for e in rows),
                              still_top=sum(overlap),by_opening_stage=overlap))
    return dict(log_sha=verified['log_sha'],stages=per_stage,
                zeros=sum(len(r['zero']) for r in verified['events']))


if __name__=='__main__':
    print(json.dumps(drift(*map(Path,sys.argv[1:])),indent=2))
