"""Final evidence pipeline. The preview fixture code is not imported here."""
from pathlib import Path
import json
from .analysis import trace_order
from .lineage import verify as verify_lineage
from .audit import (require, check_lock, check_files, check_methods, check_part,
                    check_replay, check_decision, check_addresses, check_extensions, check_time, check_counter, check_paired_k, compare_nested, text_sha, sha)
from .evidence import read, architectures
from .mechanism import by_architecture
from .telemetry import reconcile

RESULTS=Path('experiments/mosaic6/results')
DOCS=Path('docs/mosaic6')
PROTOCOL=DOCS/'protocol'
DIAGNOSTICS=DOCS/'diagnostics'
TEST=Path('docs/mosaic5/test.json')


def checked_traces(records, jobs, panel):
    """Repeat local component counts, and label every snapshot by the registered ID."""
    require(len(records)==len(jobs)==len(panel['checks'])==19,'incomplete trace panel')
    rows={r['model']+'.pt':r for r in panel['checks']}
    require(len(rows)==19,'repeated trace')
    buckets={'cum':[],'reset':[],'external':[]}
    for job in jobs:
        key=job['path'].replace(chr(92),'/')
        row=rows[key]
        require(row['task']==job['task'] and row['n']==len(job['ids']),'trace metadata')
        kind='external' if row['task']=='c10all' else ('reset' if row['method'][1]=='R' else 'cum')
        buckets[kind].append(job)
    for key,j in buckets.items():
        compare_nested(by_architecture(j),panel[key],key)
    for record in records:
        r=rows[record['snapshot'].replace(chr(92),'/')]
        method=r['method']
        task=r['task']
        require((method.startswith('L'))==(record['model']['config']['inner']=='identity'),
                'wrong trace architecture')
        require(record['task']==task,'wrong task')
        pos=9 if task=='c10all' else int(task[1:])-11
        record.update(method=method,position=pos,
                      label=f"{method} · T{pos} · {task} · {r['model']}")
        for sample,check in zip(record['samples'],record['checks'],strict=True):
            require(check['cls_match'],'CPU class mismatch')
            for name,field in [('pixel_gap','rgb_slope'),('weight_gap','slope')]:
                require(check[name]<=1e-3*max(1,abs(sample[field])),'gradient mismatch')
    verify_lineage(records)
    return trace_order(records)


def assemble(traces, names, recount=False):
    """Use fixed files only. No glob expansion over potentially stale runs."""
    hashes={}
    def load(path):
        hashes[path.as_posix()]=text_sha(path)
        return read(path)
    def protocol(name):
        return load(PROTOCOL/(name+'.json'))
    lock=check_lock(RESULTS/'lock.json')
    require(text_sha(TEST)==lock['test_sha'],'official query digest')
    summary=protocol('summary')
    check_methods(summary)
    check_decision(summary)
    replay=protocol('decomposition')
    check_replay(summary,replay)
    controls=protocol('controls')
    counter=protocol('counter')
    check_counter(counter,controls)
    pairtime=protocol('pairtime')
    startup=protocol('startup')
    check_time(pairtime)
    for k in ('20','100'):
        panel=startup[k]
        require(set(panel)==set(summary['c100'][k]['sequences'][0])|{'c10all'},'startup tasks')
        for task,row in panel.items():
            require(0<row['first_cnn_min']<=row['first_cnn_max'],'CNN startup interval')
            require(row['logical']==9 and row['unique_cnn']==3,'CNN startup counts')
            require(row['excluded']==(9 if task in ('c12','c10all') else 0),'excluded task IDs')
        for domain in ('c100','c10all'):
            matched=sum(r['logical']-r['excluded'] for task,r in panel.items()
                        if (task=='c10all')==(domain=='c10all'))
            require(pairtime[domain][k]['cnn']['matched']==matched,'CNN paired exclusions')
    extensions=protocol('extensions') if (PROTOCOL/'extensions.json').is_file() else None
    if extensions:
        check_extensions(summary,controls,extensions)
    depth=protocol('depth') if (PROTOCOL/'depth.json').is_file() else None
    parts=[]
    def source(part,k,n):
        obj=load(DIAGNOSTICS/f'{part}-{k}-{n}.json')
        parts.append(obj)
        if recount:
            from .collect import artifact
            compare_nested(obj,artifact(RESULTS,part,k,n,TEST),part+str(k))
        return obj
    data={}
    cost={}
    extra={}
    for k,n in ((20,20),(100,5)):
        entry=source('main',k,n)
        data[str(k)]=check_part(entry,summary,'main',k,n)
        c=check_part(source('control',k,3),controls,'control',k,3)
        cost[str(k)]=c['c100']['costs']
        require(c['sequences']==data[str(k)]['sequences'],'control orders')
        if depth:
            d=check_part(source('depth',k,3),depth,'depth',k,3)
            require(d['sequences']==c['sequences'],'depth orders')
            extra[str(k)]=d['c100']['costs']
    require(summary['jobs']==1800,'primary row count')
    trace=source('trace',20,1)
    files=check_files(parts,RESULTS if recount else None)
    from ..protocol.receipts import expected, receipt
    plans=expected(RESULTS/'lock.json',RESULTS/'schedule.zip')
    stages=['primary','controls','counter','probe']
    if depth:
        stages.append('depth')
    if extensions:
        stages.append('extensions')
    if (PROTOCOL/'audit-all.json').is_file():
        stages.append('all')
    digests={}
    checks={}
    for stage in stages:
        record=protocol('audit-'+stage)
        tags=receipt(record,plans,digests,stage)
        if stage=='all':
            require(tags==set(plans),'incomplete global audit')
            from ..protocol.recovery import verify as verify_restart
            restart=RESULTS/'interruption'/'check.json'
            hashes[restart.as_posix()]=text_sha(restart)
            verify_restart(RESULTS/'lock.json',RESULTS/'schedule.zip',restart,
                           [PROTOCOL/'audit-extensions.json',PROTOCOL/'audit-all.json'],
                           RESULTS if recount else None)
        checks[stage]=record['scores']
    for name,sig in files.items():
        if name.endswith('jsonl.gz'):
            require(digests.get(name)==sig,'input differs from protocol '+name)
    paired_k=protocol('paired_k') if extensions else None
    if paired_k:
        check_paired_k(paired_k,extensions,digests)
    routes=check_addresses(load(DOCS/'model'/'audit_probes.json'),digests,replay)
    tracefile=RESULTS/'trace.json'
    require(sha(tracefile)==files['trace.json'],'trace digest')
    jobs=load(tracefile)['jobs']
    records=checked_traces(traces([tracefile]),jobs,trace['results'])
    example=load(DIAGNOSTICS/'example.json')
    require(records[0]['sha256']==example['archive'] and records[0]['focus']==example['focus']
            and records[0]['samples'][0]['id']==example['id'],'changed illustrative selection')
    latency=load(RESULTS/'p07.json')
    require(set(latency['models'])=={'identity','silu','cnn','plain'},'latency panel')
    depth_profile=None
    if depth and (RESULTS/'p08.json').is_file():
        fixed=load(RESULTS/'p08.json')
        require(set(fixed['models'])=={'deep','silu','untied'},'depth latency panel')
        require(fixed['ids']==latency['ids'],'timing RGB panel')
        for field in ('task','k','seed','repeats','warm'):
            require(fixed['config'][field]==latency['config'][field],'timing protocol')
        calibrated=architectures(fixed)
        depth_profile={name:calibrated[name]['measurements'] for name in fixed['models']}
    ranking=protocol('validation/ranking')
    require(lock['primary']==ranking['original'][0]==ranking['growth'][0],'different recipe')
    ledger=load(RESULTS/'ledger.json')
    repeats=None
    if (RESULTS/'repeat_checks.json').is_file():
        repeats=load(RESULTS/'repeat_checks.json')
        n=repeats['seeds']
        require(0<n<=32 and repeats['plans']==3*n,'replica plans')
        require(repeats['counts']['.pt']==146*n and repeats['counts']['.npz']==144*n,
                'replica file counts')
        require(len(bytes.fromhex(repeats['report_sha256']))==32 and
                isinstance(repeats['unequal'],list),'replica receipt')
        runs=[r for r in ledger if r['plan']=='replica.plan']
        require(len(runs)==1 and runs[0]['code']==0 and
                runs[0]['start']<=repeats['start']<repeats['end']<=runs[0]['end'],
                'replica process boundaries')
        if recount:
            require(sha(RESULTS/'replica.json')==repeats['report_sha256'],'replica digest')
    output=dict(preview=False,paired_k=paired_k,extensions=extensions,summary=summary,datasets=data,mechanism=trace['results'],
        traces=records,example=example,names=names(),pairtime=pairtime,controls=controls,controlCosts=cost,depth=depth,depthCosts=extra,
        decomposition=replay,routeAudit=routes,sensitivity=protocol('sensitivity'),counter=counter,startup=startup,
        ranking=ranking,confirm=protocol('validation/confirm'),latency=latency,
        architectures=architectures(latency),depthProfile=depth_profile,
        repeats=repeats,telemetry=reconcile(load(RESULTS/'monitor_26832.json'),ledger,load(RESULTS/'usage.json'),lock['plans']),
        provenance=dict(freeze=text_sha(RESULTS/'lock.json'),test=lock['test_sha'],hashes=hashes,
                        files=len(files),plans=len(lock['plans']),receipts=checks))
    return output
