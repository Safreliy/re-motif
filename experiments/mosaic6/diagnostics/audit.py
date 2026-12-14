"""Reconcile operator-side aggregates and protocol estimates before building HTML."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from .analysis import close


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def require(condition, name):
    if not condition:
        raise ValueError(name)


def check_files(parts, root=None):
    files={}
    for entry in parts:
        for name,digest in entry['files'].items():
            require(Path(name).as_posix()==name and '..' not in Path(name).parts
                    and not Path(name).is_absolute(),'invalid result filename')
            require(files.setdefault(name,digest)==digest,'inconsistent input '+name)
            require(len(bytes.fromhex(digest))==32,'invalid SHA-256')
    if root is not None:
        for name,digest in files.items():
            require(sha(Path(root)/name)==digest,'file digest differs '+name)
    return files


def check_confusion(block, summary, external):
    n = len(summary['seeds'])
    orders = len(summary['orders'])
    count = 10 if external else 5
    size = 1000 if external else 100
    tasks = ['c10all'] if external else sorted(summary['sequences'][0])
    for method,ref in summary['methods'].items():
        by_task = block['confusion'][method]
        require(sorted(by_task)==tasks,'task IDs for confusion matrices')
        repeats = n*(orders if method.endswith('C') else 1)
        for stage in ('probe','adapt'):
            hit = 0
            for task in tasks:
                t=np.array(by_task[task][stage])
                require(t.shape==(count,count) and np.issubdtype(t.dtype,np.integer)
                        and (t>=0).all() and (t.sum(1)==repeats*size).all(),'confusion counts')
                hit += t.trace()
            close(hit*100/(len(tasks)*repeats*size*count),ref[stage],'counts for '+method)
    for arch in ('L','N'):
        group = block['switches'][arch]
        for stage,stem in [('probe','transfer_probe_'),('adapt','transfer_')]:
            total = group['all'][stage]
            for key,value in total.items():
                require(sum(group[t][stage][key] for t in group if t!='all')==value,'switch totals')
            for task,item in group.items():
                r=item[stage]
                require(0<=r['lost']<=r['base_correct']<=r['n']
                        and 0<=r['gained']<=r['n']-r['base_correct']
                        and 0<=r['changed_wrong']<=r['n']-r['base_correct']-r['gained'],
                        'invalid paired counts')
                ref=summary['effects'][stem+arch]
                if task=='all':
                    expected_n=n*orders*(1 if external else 7)*size*count
                    value=ref['mean']
                elif external:
                    expected_n=n*orders*size*count
                    value=ref['mean']
                else:
                    expected_n=n*ref['by_task'][task]['n_orders']*size*count
                    value=ref['by_task'][task]['mean']
                require(r['n']==expected_n,'switch denominator')
                close((r['gained']-r['lost'])*100/r['n'],value,'paired damage for '+task)


def check_part(entry, summary, part, k, seeds):
    require((entry['part'],entry['k'],entry['seeds'])==(part,k,seeds),'wrong panel metadata')
    require(entry['rows']==seeds*{'main':72,'control':207,'depth':108}[part],'wrong row count')
    panel=entry['results']
    for domain in ('c100','c10all'):
        external=domain=='c10all'
        ref=summary[domain][str(k)]
        require(ref['seeds']==list(range(seeds)) and ref['orders']==[0,1,2],'seed/order list')
        if part=='main':
            require(panel['sequences']==ref['sequences'],'task sequences')
            check_confusion(panel[domain],ref,external)
        costs=panel[domain]['costs']
        require(costs.keys()==ref['methods'].keys(),'control method names')
        for name,stats in costs.items():
            d=ref['methods'][name]
            close(stats['fit_s'],d['curve'][-1]['seconds'],'time for '+name)
            close([r['retained_bytes'] for r in stats['position']],d['bytes_position'],'size for '+name)
            close(stats['probe_accuracy'],d['probe'],'probe accuracy '+name)
            close(stats['adapt_accuracy'],d['adapt'],'adapted accuracy '+name)
            if not external:
                m=stats['source']
                require(m['n']==(0 if name=='cnn' else seeds),'pretraining runs')
                for i,p in enumerate(stats['position'],1):
                    close((m['fit_s']+p['cumulative_s'])/i,p['amortized_s'],'pretraining charge')
    return panel


def check_methods(summary):
    for domain in ('c100','c10all'):
        for k,d in summary[domain].items():
            mu=lambda x:float(np.mean(x))
            for key,e in d['effects'].items():
                for group in ('by_order','by_seed'):
                    close(mu(e[group]),e['mean'],key+' '+group)
                if domain=='c100':
                    close(mu([x for x in e['by_position'] if x is not None]),e['mean'],key+' by_position')
                    for v,vals in zip(e['by_order'],e['by_order_position'],strict=True):
                        close(mu([x for x in vals if x is not None]),v,key+' positions per order')
            if domain=='c10all':
                continue
            for name,r in d['methods'].items():
                mat=np.array(r['matrix'],dtype=float)
                require(mat.shape==(8,8) and np.array_equal(np.isfinite(mat),np.tri(8,dtype=bool)),
                        'matrix completeness')
                close(np.diag(mat),r['adapt_position'],'diagonal')
                close(mu(mat[-1]),r['final'],'final')
                close(mu(mat[-1,:7]-np.diag(mat)[:7]),r['bwt'],'backward transfer')
                close(mu(np.diag(mat)),r['adapt'],'adapt')
                close(mu(r['probe_position']),r['probe'],'probe')
                if name.endswith('C'):
                    close(d['effects']['forget_'+name]['mean'],r['forget'],'forgetting')
                else:
                    close(r['forget'],0,'reset forgetting')
            def phase(stage):
                return [mu(d['methods'][m][stage+'_position'][1:]) for m in ('LR','LC','NR','NC')]
            a,b,c,e=phase('adapt')
            p,q,r,s=phase('probe')
            for metric,observed in dict(inner=(c-a+e-b)/2,transfer=(b-a+e-c)/2,
                    interaction=(e-c)-(b-a),transfer_probe=(s-r+q-p)/2).items():
                close(d['effects'][metric]['mean'],observed,metric+' reconstructed from positions')
    return True


LOCK_SHA='5842128e69c6e8223837f317f564c5529ea4667e5dd200a989b8dd539d1cd672'


def text_sha(path):
    return sha256(Path(path).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


def check_lock(path):
    require(text_sha(path)==LOCK_SHA,'wrong evaluation lock')
    lock=json.loads(path.read_bytes())
    here=Path(__file__).resolve().parent
    checked=0
    for name,digest in lock['sources'].items():
        if name.startswith('diagnostics/') or name in ('diagnose.py','latency.py'):
            checked+=1
            require(text_sha(here/Path(name).name)==digest,'changed measurement source '+name)
    require(checked==9,'incomplete diagnostics lock')
    return lock


def check_replay(summary, replay):
    main=summary['c100']['20']
    require(replay['seeds']==main['seeds'] and replay['orders']==main['orders'],'wrong replay panel')
    require(replay['comparisons']==840,'missing replays')
    for method in ('L','N'):
        d=replay['counts'][method]
        require(d['cells']==420 and 0<=d['active']<=420 and
                d['active']<=d['sites']<=d['active']*96,'wrong inherited counts')
    for group,ref in [('L','transfer_probe_L'),('N','transfer_probe_N'),
                      ('mean','transfer_probe'),('interaction','interaction_probe')]:
        def v(key):
            return replay['effects'][key+'_'+group]['mean']
        close(v('transfer'),main['effects'][ref]['mean'],'transfer decomposition')
        close(v('routes')+v('shared'),v('transfer'),'routes + shared')
        close(v('fixed')-v('head'),v('routes'),'refit gap')


def check_decision(summary):
    flags=summary['decisions']
    require(flags['complete_grid'] and summary['resamples']==50000,'primary grid')
    estimates=summary['c100']['20']['effects']
    ok={name:estimates[name]['adjusted'][1]<=2 for name in ('forget_LC','forget_NC')}
    require(ok==flags['forgetting'],'forgetting decision')
    for name in ('inner','transfer_probe','transfer','interaction'):
        d=estimates[name]
        lo,hi=d['adjusted']
        passed=d['mean']>=2 and lo>0
        if name=='interaction':
            passed |= d['mean']<=-2 and hi<0
        require(flags['contrasts'][name]['effect']==passed,'decision '+name)
        if name.startswith('transfer'):
            require(flags['contrasts'][name]['usable']==(passed and all(ok.values())),
                    'transfer and forgetting gate')


def compare_nested(a,b,prefix=''):
    """Numeric tolerance covers last-place differences across NumPy builds."""
    if isinstance(a,dict):
        require(a.keys()==b.keys(),prefix+' keys')
        for k,v in a.items():
            compare_nested(v,b[k],prefix+'/'+k)
    elif isinstance(a,list):
        for i,(v,w) in enumerate(zip(a,b,strict=True)):
            compare_nested(v,w,prefix+'/'+str(i))
    elif isinstance(a,float):
        close(a,b,prefix,tol=1e-9)
    else:
        require(a==b,prefix+' differs')


def check_extensions(summary,controls,extensions):
    """Verify that enlarged panels reproduce their disjoint subsets."""
    total=0
    def verify(base,extra,pooled,fields):
        if extra['orders']==base['orders']:
            require(set(extra["seeds"]).isdisjoint(base["seeds"]) and
                    base['seeds']+extra['seeds']==pooled['seeds'],'misaligned extra seeds')
        else:
            require(base['seeds']==extra['seeds']==pooled['seeds'] and
                    base['orders']+extra['orders']==pooled['orders'],'misaligned extra orders')
        def size(panel):
            return len(panel['orders'])*len(panel['seeds'])
        n,m=size(base),size(extra)
        require(n+m==size(pooled),'extension coverage')
        for area in fields:
            for k,r in pooled[area].items():
                for field,value in (r.items() if area=='methods' else [('mean',r['mean'])]):
                    expected=(base[area][k][field]*n+extra[area][k][field]*m)/(n+m)
                    close(expected,value,'extended '+area+' '+field)
    for domain in ('c100','c10all'):
        for k,g in extensions[domain].items():
            if 'extra' in g:
                verify(summary[domain][k],g['extra'],g['pooled'],('effects','methods'))
            if 'fourth' in g:
                verify(g['pooled'],g['fourth'],g['pooled4'],('effects','methods'))
            if 'controls_extra' in g:
                verify(controls[domain][k],g['controls_extra'],g['controls_pooled'],
                       ('transfers','all_tasks','methods'))
            total+=len(g)
    require(total>0,'empty extension')


def check_addresses(raw, digests, replay):
    """Link the model-side and protocol-side checks using the SHA of all 60 streams."""
    require(raw['mismatches']==0 and raw['checked']['probe_rows']==840,'probe review')
    require(len({f['path'] for f in raw['files']})==len(raw['files'])==60,'probe coverage')
    for item in raw['files']:
        require(digests[item['path']]==item['sha256'],'changed file '+item['path'])
    result={}
    for row in raw['summary']:
        key={'silu':'N','identity':'L'}[row['inner']]
        count=replay['counts'][key]
        total=row['total']
        require((total['active'],total['n'],total['nonempty'])==
                (count['sites'],count['cells'],count['active']),'active routes')
        require(sum(row['lineage_lengths'].values())==total['active'],'lineage distribution')
        for name,pair in [('fixed','fixed'),('refit','routes')]:
            score=replay['effects'][pair+'_'+key]
            close(total[name+'_pp'],score['mean'],'parent ablation')
            close([x[name+'_pp'] for x in row['positions']],score['by_position'][1:],
                  'position on parent replacement')
        result[key]=row
    require(set(result)=={'L','N'},'missing activation')
    return result


def check_time(pairtime):
    for domain,n in [('c100',72),('c10all',9)]:
        for k in ('20','100'):
            panel=pairtime[domain][k]
            require(set(panel)=={'NR','LC','cnn','plain_C'},'time controls')
            for name,d in panel.items():
                require(d['n']==n and 0<=d['matched']<=n,'paired time count')
                close(d['matched']/n,d['coverage'],'paired time mask')
                if d['matched']==0:
                    require(all(d[x] is None for x in ('budget','seconds_gap','abs_seconds_gap','difference_pp'))
                            and all(d[x][y] is None for x in ('NC','other') for y in ('accuracy','seconds','steps'))
                            and all(not d[x]['steps_hist'] for x in ('NC','other')),'unmatched time values')
                    continue
                for key in ['NC','other']:
                    r=d[key]
                    hist=r['steps_hist']
                    require(0<=r['seconds']<=d['budget']+1e-9,'exceeded wall clock')
                    require(sum(hist.values())==d['matched'],'time steps count')
                    close(sum(int(s)*v for s,v in hist.items())/d['matched'],r['steps'],'time steps')
                close(d['NC']['accuracy']-d['other']['accuracy'],d['difference_pp'],'time gains')
                close(d['NC']['seconds']-d['other']['seconds'],d['seconds_gap'],'elapsed gap')
                require(d['abs_seconds_gap']>=abs(d['seconds_gap'])-1e-9,'absolute time gap')


def check_counter(counter,controls):
    """Validate the extended-source baseline against the exact primary subset."""
    for domain,n in [('c100',126),('c10all',18)]:
        observed=counter[domain]
        require(observed['n']==n,'extended source rows')
        for phase in ('probe','adapt'):
            for arm in ('L','N'):
                prefix=arm+'_'+phase
                r,s,c=observed['means_reset_longer_cum'][prefix]
                close(s-r,observed['effects'][prefix+'_longer_minus_reset']['mean'],'source vs reset')
                close(c-s,observed['effects'][prefix+'_cum_minus_longer']['mean'],'C vs source')
                close(c-r,controls[domain]['20']['transfers']['main_'+prefix]['mean'],'counter sample')
            for term in ('longer_minus_reset','cum_minus_longer'):
                tail='_'+phase+'_'+term
                value=sum(observed['effects'][arm+tail]['mean'] for arm in ('L','N'))/2
                close(value,observed['effects']['mean'+tail]['mean'],'counter marginal')


def check_paired_k(raw, extensions, digests):
    """For the matched first three orders, rederive marginal and paired differences."""
    require(raw['post_hoc'] and raw['seeds']==list(range(32)) and raw['orders']==[0,1,2]
            and raw['positions']==list(range(2,9)), 'K comparison')
    require((raw['paired_cells'],raw['nested_supports'],raw['paired_jobs'])==(672,256,2048),
            'paired K coverage')
    files={f'm{k}s{s:02}{kind}.jsonl.gz' for k in (20,100) for s in range(32)
           for kind in ('scores','classes')}
    require(files==raw['inputs_sha256'].keys()
            and all(digests[name]==raw['inputs_sha256'][name] for name in files),
            'paired K inputs')
    effects=raw['effects']
    for k in ('20','100'):
        other=extensions['c100'][k]['pooled']
        require(raw['seeds']==other['seeds'] and raw['orders']==other['orders'],'K alignment')
        for key,ref in other['effects']['transfer'].items():
            close(effects['k'+k][key],ref,'K transfer '+key)
    for r in effects.values():
        tab=np.asarray(r['by_order_position'],dtype=float)
        require(tab.shape==(3,8) and np.isnan(tab[:,0]).all() and r['by_position'][0] is None,'T1 mask')
        close(tab[:,1:].mean(axis=1),r['by_order'],'K order')
        close(tab[:,1:].mean(axis=0),r['by_position'][1:],'K position')
        close([tab[:,1:].mean(),np.mean(r['by_seed'])],r['mean'],'K mean')
    for key in ('mean','by_seed','by_order_position'):
        a,b,d=[np.asarray(effects[k][key],dtype=float) for k in ('k20','k100','delta')]
        if key=='by_order_position':
            a,b,d=[x[:,1:] for x in (a,b,d)]
        close(b-a,d,'K difference '+key)
