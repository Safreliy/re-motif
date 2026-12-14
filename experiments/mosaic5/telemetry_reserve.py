"""Forecast a full run via observed deterministic times. No accuracy dependence."""
from pathlib import Path
import json,statistics,sys

def timings(root,arch,local=False):
    def rows(p):
        return [json.loads(f.read_bytes()) for f in (root/p).glob('*.json')]
    def median(samples):
        return statistics.median(list(samples))
    def cost(p,method):
        return median(x['seconds'] for x in rows(p) if x['method']==method)
    if arch=='standard':
        source=median(x['seconds'] for x in rows('a14') if x['method']=='source' and x['first_step']==0)
        st=median(x['seconds'] for x in rows('a19') if x['method'].endswith('_st'))
    else:
        source=5*median(x['seconds'] for x in rows('a17') if x['method']=='source' and x['width']==int(arch[3:]))
        st=cost('p08',arch+'_st')
    # p08 records two transfers per architecture + method; the 20% reserve allows for C10 query I/O.
    controls={k:cost('p07',k) for k in ('cnn','cnn_aug','linear_q4','iv_grow','iv_static')}
    controls.update({k:cost('p08',arch+'_'+k) for k in ('fixed','randomize','free','discrete')})
    local_source,local_st=source,st
    if local and arch!='standard':
        width=int(arch[3:])
        local_source=5*median(x['seconds'] for x in rows('b09') if x['method']=='source' and x['width']==width)
        local_st=median(x['seconds'] for x in rows('b09') if x['method'].endswith(str(width)))
        plan='a21' if width==48 else 'a22'
        if (root/(plan+'.done')).exists():
            source=median(x['seconds'] for x in rows(plan) if x['method']=='source')
            st=median(x['seconds'] for x in rows(plan) if x['method'].endswith('_st'))
    total=10*(source+local_source)+60*(st+local_st)
    matrix_s=2*(st+local_st)
    def estimate(cells):
        return dict(only_pair_min=cells*2*st/60,matrix_min=cells*matrix_s/60,
                    matrix_controls_min=cells*(matrix_s+sum(controls.values()))/60)
    k100=estimate(135)
    extras={} if not local else dict(local_source_s=local_source,local_st_s=local_st,
                      c100_all_matrix_min=40*matrix_s/60,c10_all_512_matrix_min=5*matrix_s*512/160/60)
    return dict(seconds=dict(source=source,adapt=st,**controls),source_confirm_min=total/60,k100=k100,**extras,
                with20pct_min=1.2*(total/60+k100['matrix_controls_min']),
                postfreeze20pct_min=1.2*k100['matrix_controls_min'],
                extra_k20=estimate(135),c10_k500=estimate(15),c10_all_fit=estimate(5))

if __name__=='__main__':
    print(json.dumps({a:timings(Path(sys.argv[1]),a,'--local' in sys.argv) for a in ('standard','pyr48','pyr64')},indent=1))
