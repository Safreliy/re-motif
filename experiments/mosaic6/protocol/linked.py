"""Independent arithmetic checks on published aggregates. No access to predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from .raw import check
from .receipts import close, panel


def eq(a, b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=0,equal_nan=True)


def linear(total, left, right, sign=1):
    for field in ('mean','by_seed','by_order','by_position','by_order_position'):
        if field in total:
            x,y,z = (np.asarray(v[field],float) for v in (total,left,right))
            eq(x,y+sign*z)


def verify_depth(data):
    for domain in ('c100', 'c10all'):
        for k in ('20', '100'):
            row = data[domain][k]
            check(row['seeds'] == row['orders'] == [0, 1, 2], 'depth coverage')
            methods = row['methods']
            for variant in ('silu', 'untied', 'deep'):
                c, r = methods[variant+'_C'], methods[variant+'_R']
                for stage in ('probe', 'adapt'):
                    effect = row['transfers'][variant+'_'+stage]
                    if domain == 'c100':
                        axis = stage+'_position'
                        diff = np.subtract(c[axis], r[axis])
                        eq(diff[1:], effect['by_position'][1:])
                        eq(np.mean(diff[1:]), effect['mean'])
                    else:
                        eq(c[stage]-r[stage], effect['mean'])
                if variant != 'silu':
                    effect = row['all_tasks']['tied_minus_'+variant]
                    tied = methods['silu_C']
                    eq(tied['adapt']-c['adapt'], effect['mean'])
                    if domain == 'c100':
                        eq(np.subtract(tied['adapt_position'], c['adapt_position']),
                           effect['by_position'])


def verify_times(data):
    for name,size in [('c100',72),('c10all',9)]:
        for k in ('20','100'):
            for key in ('NR','LC','cnn','plain_C'):
                record=data[name][k][key]
                n=record['matched']
                check(0<=n<=record['n']==size, 'time coverage')
                close(record['coverage'],n/size)
                if not n:
                    continue
                a,b=record['NC'],record['other']
                for side in (a,b):
                    hist=side['steps_hist']
                    check(sum(hist.values())==n and min(hist.values())>0,'step count')
                    close(side['steps'],sum(int(s)*v for s,v in hist.items())/n)
                    check(0<=side['seconds']<=record['budget']+1e-10, 'time budget')
                    check(0<=side['accuracy']<=100, 'accuracy range')
                close(a['accuracy']-b['accuracy'],record['difference_pp'])
                close(a['seconds']-b['seconds'],record['seconds_gap'])
                check(record['abs_seconds_gap']+1e-10>=abs(record['seconds_gap']), 'time gap')
                # In each pair one member necessarily reaches its own final checkpoint.
                close(record['abs_seconds_gap'],2*record['budget']-a['seconds']-b['seconds'])


def extensions(data, summary, control):
    for domain in ('c100','c10all'):
        for k, base in [('20',20), ('100',5)]:
            cells=data[domain][k]
            for pooled,added,prior,num,den,objects in (
                ('pooled','extra',summary[domain][k],base,'seeds',('effects','methods')),
                ('pooled4','fourth',cells.get('pooled'),3,'orders',('effects','methods')),
                ('controls_pooled','controls_extra',control[domain][k],3,'seeds',
                 ('transfers','all_tasks','methods'))):
                if not ({pooled,added}&cells.keys()):
                    continue
                old,new,both=prior,cells[added],cells[pooled]
                check(old[den]+new[den]==both[den] and len(old[den])==num, 'pool assignment')
                w=num/len(both[den])
                for obj in objects:
                    for key, val in both[obj].items():
                        a,b=old[obj][key],new[obj][key]
                        for metric in ('mean',) if obj!='methods' else val:
                            close(val[metric],w*a[metric]+(1-w)*b[metric])
                        if obj!='methods':
                            if den=='seeds':
                                eq(val['by_order'],w*np.asarray(a['by_order'])+(1-w)*np.asarray(b['by_order']))
                            else:
                                eq(val['by_order'],a['by_order']+b['by_order'])


def verify(base):
    def read(name):
        return json.loads((base/(name+'.json')).read_bytes())
    summary=read('summary')
    replay=read('decomposition')
    control=read('controls')
    counter=read('counter')
    for arm in ('L','N'):
        n=replay['counts'][arm]
        check(0<=n['active']<=n['cells']==420 and n['active']<=n['sites'],'site count')
    check(replay['comparisons']==840, 'probe count')
    r=replay['effects']
    effects=summary['c100']['20']['effects']
    for label,source in zip(('L','N','mean','interaction'),
                            ('transfer_probe_L','transfer_probe_N','transfer_probe','interaction_probe')):
        total=r['transfer_'+label]
        for field,values in total.items():
            eq(np.asarray(values,float),np.asarray(effects[source][field],float))
        linear(total,r['routes_'+label],r['shared_'+label])
        linear(r['fixed_'+label],r['routes_'+label],r['head_'+label])
    for domain in ('c100','c10all'):
        extended=counter[domain]['effects']
        for k in ('20','100'):
            primary=summary[domain][k]
            panel(primary,domain=='c10all')
            matched=control[domain][k]['transfers']
            for arm in ('L','N'):
                for stage,contrast in [('probe','transfer_probe_'),('adapt','transfer_')]:
                    suffix=arm+'_'+stage
                    orig=matched['main_'+suffix]
                    eq(primary['effects'][contrast+arm]['by_seed'][:3],orig['by_seed'])
                    linear(matched['growth_effect_'+suffix],orig,matched['nogrowth_'+suffix],-1)
                    if k=='20':
                        linear(orig,extended[suffix+'_cum_minus_longer'],
                               extended[suffix+'_longer_minus_reset'])
    print('verified primary, controls, counter and decomposition')
    if (base/'extensions.json').exists():
        extensions(read('extensions'),summary,control)
        print('verified pooled and additional blocks')
    if (base/'paired_k.json').exists():
        q=read('paired_k')
        r=q['effects']
        linear(r['delta'],r['k100'],r['k20'],-1)
        check(q['nested_supports']==256 and q['paired_cells']==672 and q['paired_jobs']==2048,
              'paired support coverage')
        ext=read('extensions')['c100']
        hashes=read('audit-extensions')['inputs_sha256']
        expected={f'm{k}s{s:02}{kind}.jsonl.gz' for k in (20,100) for s in range(32)
                  for kind in ('classes','scores')}
        check(q['inputs_sha256']=={f:hashes[f] for f in expected}, 'paired input digests')
        for k in ('20','100'):
            for field in ('mean','by_order','ci95','chain95'):
                eq(r['k'+k][field],ext[k]['pooled']['effects']['transfer'][field])
        print('verified paired support comparison')
    if (base/'depth.json').exists():
        verify_depth(read('depth'))
        print('verified fixed depth controls')
    if (base/'pairtime.json').exists():
        verify_times(read('pairtime'))
        print('verified paired time budgets')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',nargs='?',type=Path,default=Path('docs/mosaic6/protocol'))
    verify(p.parse_args().directory)
