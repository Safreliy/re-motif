"""Reconcile immutable RUN-06 primary rows, checkpoints, and operator journals."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import run


ARGS = ('shared2001','dp6')
CHECKPOINTS = (
    ('shared2001',0,244,'interruption-prefix-sha256.json','interruption-20261220T235704Z.json'),
    ('dp6',0,189,'interruption-dp6-prefix-sha256.json','interruption-20261221T015916Z.json'),
    ('dp6',189,24,'interruption-dp6-213-sha256.json','interruption-20261221T021805Z.json'),
)
DOMAINS_CAP = {'sql':128,'python':64,'documents':64}


def require(condition,label):
    if not condition:
        raise ValueError(f'RUN-06 integrity: {label}')


def read(path):
    return json.loads(path.read_bytes())


def pref_count(events,label):
    return [event for event in events if event['event']==label]


def main(args):
    p = args.delivery
    e = p/'evidence'
    summary = json.loads(run.read_checked(p/'summary.json',args.summary_sha))
    manifest = json.loads(run.read_checked(e/'full-manifest.json',summary['seal_sha256']))
    references = run.jsonl(run.read_checked(args.references,manifest['reference_sha256']))
    ids = manifest['task_ids']
    eos = set(manifest['eos_ids'])
    require(len(ids)==len(set(ids))==300 and ids==[r['id'] for r in references]
            and Counter(r['domain'] for r in references)==dict.fromkeys(DOMAINS_CAP,100),
            'immutable 300-task cohort')
    require(run.sha(e/'run06-primary-launch.json')==summary['launch_sha256']
            and read(e/'binding.json')['plan_sha256']==summary['plan_sha256']
            and read(e/'watchdog.json')['state']=='done', 'launch, plan or terminal watchdog')
    journal = run.jsonl((e/'journal.jsonl').read_bytes())
    aborted = [row for row in pref_count(journal,'watchdog_end') if row['state']=='stopped']
    require(len(aborted)==3 and len(pref_count(journal,'job_end'))==2, 'watchdog interruptions and exits')
    raw, arm_checks = {}, {}
    same_dd5 = set()
    for arm in ARGS:
        expected = summary['arms'][arm]
        ident = read(e/arm/'identity.json')
        require(ident['arm']==arm and ident['manifest']==summary['seal_sha256']
                and ident['recipe']==manifest['arm_recipe_sha256'][arm], f'run identity {arm}')
        require(read(e/arm/'receipt.json')==expected['receipt']
                and expected['receipt']['script_sha256']==manifest['runner_sha256']
                and expected['receipt']['plan_sha256']==summary['plan_sha256']
                and expected['receipt']['rc']==0, f'terminal receipt {arm}')
        raw[arm] = run.read_checked(p/f'{arm}.jsonl',expected['sha256']).splitlines(keepends=True)
        rows = [json.loads(line) for line in raw[arm]]
        require(len(rows)==expected['rows']==300 and [row['id'] for row in rows]==ids
                and all(row['arm']==arm for row in rows)
                and [row['token_sha256'] for row in rows]==manifest['token_sha256s'],
                f'output coverage {arm}')
        require(Counter(row['status'] for row in rows)==expected['statuses']
                and Counter(row['stop'] for row in rows)==expected['stops'], f'status counts {arm}')
        for row,ref in zip(rows,references,strict=True):
            emitted = row['output_ids']
            if row['status']=='ok':
                cap = DOMAINS_CAP[ref['domain']]
                require(1<=len(emitted)<=cap and not eos.intersection(emitted[:-1])
                        and ((row['stop']=='eos' and emitted[-1] in eos)
                             or (row['stop']=='token_limit' and len(emitted)==cap and emitted[-1] not in eos)),
                        f'token stop {arm}/{row["id"]}')
        journals = sorted((e/arm).glob('events-*.jsonl'))
        committed = []
        segments = []
        for path in journals:
            events = run.jsonl(path.read_bytes())
            starts = pref_count(events,'start')
            assembly = pref_count(events,'assembly')
            require(len(starts)==len(assembly)==1 and starts[0]['identity']==ident
                    and starts[0]['tokenizer_sha256']==manifest['tokenizer_sha256']
                    and assembly[0]['profile']=='dd5'
                    and assembly[0]['bank_seed']==(2001 if arm=='shared2001' else None),
                    f'same profile on retries {arm}')
            same_dd5.add(json.dumps(assembly[0]['nonrouted'],sort_keys=True))
            committed.extend(row['id'] for row in pref_count(events,'task_committed'))
            segments.append(dict(journal_sha256=run.sha(path), rows=len(pref_count(events,'task_committed'))))
        require(committed==ids and expected['journal_commits']=={'events':300,'logs':len(journals)},
                f'exactly one outcome commit per task {arm}')
        arm_checks[arm] = dict(rows=300, raw_sha256=expected['sha256'], stop_counts=expected['stops'],
                               status_counts=expected['statuses'], segments=segments)
    require(len(same_dd5)==1,'matched non-routed dd5 signatures')

    retained = []
    summary_boundaries = {(r['arm'],r['start_index'],r['rows']):r for r in summary['retained_prefixes']}
    for arm,first,count,ledger_name,interrupt_name in CHECKPOINTS:
        led = read(e/ledger_name)
        interrupt = read(e/interrupt_name)
        declared = summary_boundaries[(arm,first,count)]
        event_file = e/arm/led['event_file']
        require(led['arm']==arm and len(led['files'])==led['count']==count
                and led.get('start_index',0)==first
                and run.sha(e/ledger_name)==declared['ledger_sha256']
                and run.sha(event_file)==declared['interrupted_event_sha256']==led['event_file_sha256'],
                f'checkpoint receipt {arm}/{first}')
        require(interrupt['checkpoints']==first+count and interrupt['old_active']==interrupt['old_pending']
                ==interrupt['xxi_workers']==0
                and 'Permission denied' in interrupt['watchdog']['reason'], f'interruption record {arm}/{first}')
        stopped = datetime.fromisoformat(led['interruption_utc'])
        events = pref_count(run.jsonl(event_file.read_bytes()),'task_committed')
        require([row['id'] for row in events]==ids[first:first+count] and all(row['wall_utc']<stopped.timestamp() for row in events),
                f'original commits before interruption {arm}/{first}')
        for i,row in enumerate(led['files'],first):
            line = raw[arm][i]
            require(row['index']==i and row['id']==ids[i] and row['bytes']==len(line)
                    and row['sha256']==hashlib.sha256(line).hexdigest()
                    and datetime.fromisoformat(row['last_write_utc'])<=stopped,
                    f'checkpoint SHA, bytes and timestamp {arm}/{i}')
        retained.append(dict(arm=arm,first_index=first,rows=count,incident_utc=led['interruption_utc'],
                             ledger_sha256=declared['ledger_sha256'], event_log_sha256=led['event_file_sha256'],
                             capture_relation=led['capture_relation']))
    result = dict(state='replayed',summary_sha256=args.summary_sha,seal_sha256=summary['seal_sha256'],
                  plan_sha256=summary['plan_sha256'],launch_sha256=summary['launch_sha256'],arms=arm_checks,
                  retained_checkpoints=retained,journal_sha256=run.sha(e/'journal.jsonl'),
                  first_queue_event_utc=journal[0]['utc'],last_queue_event_utc=journal[-1]['utc'])
    run.atomic_row(args.output,result)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--delivery',type=Path,required=True)
    cli.add_argument('--summary-sha',required=True)
    cli.add_argument('--references',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    main(cli.parse_args())
