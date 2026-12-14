"""Quick standard-library check of a bundled VI report against the checkout.

Does not execute HTML or require PyTorch, NumPy, or the raw prediction streams.
Run the complete report --check --recount for a numerical regeneration.
"""
import argparse
import hashlib
import json
from pathlib import Path


def require(ok, key):
    if not ok:
        raise ValueError(key)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(file):
    raw=file.read_bytes()
    marker=b'<script id="evidence" type="application/json">'
    require(raw.count(marker)==1,'embedded JSON marker')
    data=json.loads(raw.partition(marker)[2].partition(b'</script>')[0])
    require(data.get('preview') is False,'not a final report')
    p=data['provenance']
    results='experiments/mosaic6/results/'
    docs='docs/mosaic6/'
    paths={**p['hashes'],results+'lock.json':p['freeze'],'docs/mosaic5/test.json':p['test']}
    for name,signature in paths.items():
        path=Path(name)
        require(not path.is_absolute() and '..' not in path.parts and
                name.startswith((results,docs,'docs/mosaic5/')),name)
        require(digest(path.read_bytes().replace(b'\r\n',b'\n'))==signature,name)
    def read(key):
        require(key in paths,'missing hash '+key)
        return json.loads(Path(key).read_bytes())
    for name in ('summary','controls','pairtime','startup','counter','decomposition','sensitivity',
                 'extensions','paired_k','depth','validation/ranking','validation/confirm'):
        target=docs+'protocol/'+name+'.json'
        field=name.split('/')[-1]
        if name in ('extensions','paired_k','depth') and not Path(target).exists():
            require(data[field] is None,name)
            continue
        require(data[field]==read(target),name)
    require(data['latency']==read(results+'p07.json'),'latency')
    if Path(results+'repeat_checks.json').exists():
        require(data['repeats']==read(results+'repeat_checks.json'),'replica receipt')
        if Path(results+'replica.json').exists():
            require(data['repeats']['report_sha256']==digest(Path(results+'replica.json').read_bytes()),
                    'replica log')
    require(data['example']==read(docs+'diagnostics/example.json'),'example')
    for k,n in [('20',20),('100',5)]:
        for part,field,m in [('main','datasets',n),('control','controlCosts',3),('depth','depthCosts',3)]:
            if part=='depth' and data['depth'] is None:
                continue
            r=read(docs+f'diagnostics/{part}-{k}-{m}.json')['results']
            require(data[field][k]==(r if part=='main' else r['c100']['costs']),field+' '+k)
    require(data['mechanism']==read(docs+'diagnostics/trace-20-1.json')['results'],'mechanism')
    require(len(data['traces'])==len(read(results+'trace.json')['jobs'])==19,'trace count')
    archives=set()
    for t in data['traces']:
        name=t['archive']
        require(Path(name).name==name and name.endswith('.mv6'),name)
        require(digest(Path(results+name).read_bytes())==t['sha256'],name)
        archives.add(name)
    require(len(archives)==19,'unique archives')
    u=read(results+'usage.json')
    telemetry=data['telemetry']
    ledger=read(results+'ledger.json')
    monitor=read(results+'monitor_26832.json')
    require(telemetry['plans']==len(ledger)==u['processes'],'plan count')
    require(telemetry['all']['samples']==len(monitor)==u['samples'],'samples')
    seconds=joules=0
    gaps=[]
    for a,b in zip(monitor,monitor[1:]):
        elapsed=b[0]-a[0]
        require(elapsed>0,'non-monotonic clock')
        if elapsed>5:
            gaps.append(elapsed)
        else:
            seconds+=elapsed
            joules+=elapsed*(a[3]+b[3])/2
    require(gaps==[g['seconds'] for g in telemetry['gaps']],'gap durations')
    require(abs(seconds-telemetry['observed_s'])<1e-7,'observed duration')
    require(abs(seconds+sum(gaps)-telemetry['span_s'])<1e-7,'elapsed duration')
    require(abs(joules/3_600_000-telemetry['device_kwh'])<1e-10,'device energy')
    interrupted={r['plan'] for r in ledger if r['code']==-1}
    attempts=[r for r in ledger if r['plan'] in interrupted]
    require([(r['plan'],r['code']) for r in attempts]==
            [(r['plan'],r['code']) for r in telemetry['interrupted']],'interrupted attempts')
    lock=read(results+'lock.json')['plans']
    require(all(r['sha256']==lock[r['plan']] for r in attempts),'retry plan SHA')
    require(abs(telemetry['all']['mean_gpu_pct']-u['gpu_mean'])<1e-9,'GPU utilization')
    return dict(html_sha256=digest(raw),bytes=len(raw),json_files=len(paths),archives=len(archives),
                models=data['summary']['jobs'],plans=telemetry['plans'],samples=u['samples'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',nargs='?',type=Path,default=Path('REPORT-MOSAIC-6.html'))
    print(json.dumps(verify(parser.parse_args().file),sort_keys=True))
