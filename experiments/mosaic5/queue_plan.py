import json
from pathlib import Path
SPLITS = "3d167866fd444ed7a5b9c9192da9a1fcef77504f06abc2961cf36ac525ab3b57"

def plan(name,jobs,**kw):
    assert len(jobs)==len({j['id'] for j in jobs})
    Path(name+'.plan').write_bytes(json.dumps(dict(splits=SPLITS,jobs=jobs,**kw),indent=1).encode())

def transfer(method,task,bank=0,support=0,k=100,split='validation',spatial=False,growth=False,**kw):
    return dict(id=f'{method}_{task}_{k}_{bank}_{support}',method=method,task=task,k=k,
                bank=bank,support=support,spatial=spatial,growth=growth,split=split,**kw)

if __name__=='__main__':
    plan('a01',[transfer(m,t,b,r) for b in range(2) for r in range(3)
                for t in ['c10','c11'] for m in ['linear_q4','cnn','cnn_aug']])
    jobs = []
    for spatial in [True,False]:
        name = 'static' if spatial else 'local'
        jobs.append(dict(id='s_'+name,method='source',spatial=spatial,growth=False,bank=0,steps=300,aug=True))
        jobs.extend(transfer(name,t,spatial=spatial,steps=80,source='a02/s_'+name+'.pt') for t in ['c10','c11'])
    plan('a02',jobs)
    plan('a03',[transfer(n,t,support=r,spatial=True,steps=80,source='a02/s_static.pt',
                          hard=n!='soft',fixed=n=='fixed',record_soft=True)
                for r in range(3) for t in ['c10','c11'] for n in ['static','soft','fixed']])
    jobs = []
    for growth in [False,True]:
        name = 'grow' if growth else 'static'
        jobs.append(dict(id='s_'+name,method='source',spatial=True,growth=growth,bank=0,steps=600,aug=True,grow=[200,400]))
        jobs.extend(transfer(name+suffix,t,spatial=True,growth=growth,steps=80,source='a04/s_'+name+'.pt',
                             fixed=suffix=='_fixed',aug=suffix=='_aug')
                    for t in ['c10','c11'] for r in [0] for suffix in ['','_fixed','_aug'])
    plan('a04',jobs)
    plan('a05',[transfer(name+'_'+mode,t,support=r,spatial=True,growth=name=='grow',
                         steps=80,source='a04/s_'+name+'.pt',fixed=mode=='fixed',
                         aug=True,layers=mode if mode in ('early','late') else None)
                for r in range(3) for t in ['c10','c11'] for name in ('static','grow')
                for mode in ('full','early','late','fixed')])
    jobs = []
    for bank in [0,1]:
        for skip in [False,True]:
            name = 'skip' if skip else 'static'
            source='s_'+name+str(bank)
            jobs.append(dict(id=source,method='source',spatial=True,skip=skip,growth=False,bank=bank,steps=300,aug=True))
            jobs.extend(transfer(name,t,bank,r,spatial=True,steps=80,source='a06/'+source+'.pt')
                        for t in ['c10','c11'] for r in range(3))
    plan('a06',jobs)
    jobs = []
    for bank in [0,1]:
        for margin in [1.,.1]:
            for growth in [False,True]:
                name = ('grow' if growth else 'static')+('_m' if margin<1 else '')
                source='s_'+name+str(bank)
                jobs.append(dict(id=source,method='source',spatial=True,margin=margin,growth=growth,
                                 bank=bank,steps=600,aug=True,grow=[200,400]))
                jobs.extend(transfer(name,t,bank,r,spatial=True,growth=growth,steps=80,source='a07/'+source+'.pt')
                            for t in ['c10','c11'] for r in range(3))
    plan('a07',jobs)
    plan('a08',json.loads(Path('a05.plan').read_bytes())['jobs'],source='a05',entry='trainer_moments.py')
    jobs = []
    for bank in [0,1]:
        for unit in [False,True]:
            for growth in [False,True]:
                name = ('local_grow' if growth else 'local')+('_unit' if unit else '')
                source='s_'+name+str(bank)
                jobs.append(dict(id=source,method='source',spatial=False,unit=unit,growth=growth,
                                 bank=bank,steps=600,aug=True,grow=[200,400]))
                jobs.extend(transfer(name,t,bank,r,spatial=False,growth=growth,steps=80,source='a09/'+source+'.pt')
                            for t in ['c10','c11'] for r in range(3))
    plan('a09',jobs)
    plan('a10',[transfer(name+'_'+mode,t,bank,r,spatial=True,growth=name=='grow',
                         steps=80,source='a07/s_'+name+str(bank)+'.pt',fixed=mode=='fixed',
                         control=None if mode=='fixed' else mode,extra=80 if mode in ('scratch','free') else 0)
                 for mode in ['fixed','randomize','discrete','free','scratch']
                 for bank in [0,1] for r in range(3) for t in ['c10','c11'] for name in ('static','grow')])
    plan('p01',[],entry='telemetry_profile.py',sources=['a07/s_static0.pt','a07/s_grow0.pt'])
    jobs = []
    for bank in [0,1]:
        for name in ['static','frequency','removal','random']:
            source='s_'+name+str(bank)
            jobs.append(dict(id=source,method='source',spatial=True,growth=name!='static',
                             bank=bank,steps=600,aug=True,grow=[200,400],
                             factory=dict(mode='frequency' if name=='static' else name,audit=True)))
            jobs.extend(transfer(name+('_drop' if drop else ''),t,bank,r,spatial=True,growth=name!='static',
                                 steps=80,drop=drop,source='a11/'+source+'.pt')
                        for t in ['c10','c11'] for r in range(3)
                        for drop in ([False] if name=='static' else [False,True]))
    plan('a11',jobs)
    plan('a12',[transfer(name+'_'+mode,t,bank,r,spatial=True,growth=name=='grow',
                         steps=160,source='a07/s_'+name+str(bank)+'.pt',fixed=mode=='fixed',
                         aug=mode=='aug')
                 for mode in ['st','fixed','aug'] for bank in [0,1] for r in range(3)
                 for t in ['c10','c11'] for name in ('static','grow')])
    plan('a13',[transfer('iv_grow' if g else 'iv_static',t,bank,r,growth=g,
                         source=f'h01/{2*bank+int(g):05d}.pt')
                 for bank in range(5) for r in range(3) for t in ['c10','c11'] for g in [False,True]])
    for p,det in [('p02',False),('p03',True)]:
        jobs = []
        for rep in [0,1]:
            source='s_freq'+str(rep)
            jobs.append(dict(id=source,method='source',spatial=True,growth=True,
                             bank=0,steps=600,aug=True,grow=[200,400],factory=dict(mode='frequency',audit=True)))
            jobs.extend(transfer('freq'+str(rep),t,0,0,spatial=True,growth=True,
                                 steps=80,source=p+'/'+source+'.pt')
                        for t in ['c10','c11'])
        plan(p,jobs,deterministic=det)
    jobs=[]
    for bank in range(3):
        for name in ['static','frequency','trunk']:
            source='s_'+name+str(bank)
            cp='a15/pre2_'+str(bank)+'.ckpt'
            ck={'600':'a15/'+source+'.ckpt'}
            if name=='frequency':
                ck['400']=cp
            jobs.append(dict(id=source,method='source',spatial=True,growth=name!='static',bank=bank,steps=600,
                             aug=True,grow=[200,400],factory=dict(mode='frequency',audit=True,trunk=name=='trunk'),
                             save_steps=ck,resume=cp if name=='trunk' else None))
            jobs.extend(transfer(name,t,bank,r,spatial=True,growth=name!='static',steps=80,source='a15/'+source+'.pt')
                        for t in ['c10','c11'] for r in range(3))
    plan('a15',jobs,deterministic=True)
    # 600-step ST80 references are the exact deterministic a15 rows.
    jobs=[]
    for bank in range(3):
        for sched in ['early','late','short']:
            for method in ['static','frequency']:
                name=sched+'_'+method
                src='s_'+name+str(bank)
                ref='a15/s_'+method+str(bank)
                if sched!='short':
                    jobs.append(dict(id=src,method='source',spatial=True,growth=method!='static',bank=bank,
                                     steps=3000,aug=True,grow=[200,400] if sched=='early' else [1000,2000],
                                     factory=dict(mode='frequency',audit=True),
                                     resume=ref+'.ckpt' if sched=='early' else None))
                jobs.extend(transfer(name+'_'+mode,t,bank,r,spatial=True,growth=method!='static',
                                     steps=80 if mode=='st80' else 160,aug=mode.endswith('aug'),
                                     fixed=mode.startswith('fixed'),
                                     source=(ref if sched=='short' else 'a14/'+src)+'.pt')
                            for mode in ['st80','st','st_aug','fixed','fixed_aug']
                            if sched!='short' or mode!='st80'
                            for t in ['c10','c11'] for r in range(3))
    plan('a14',jobs,deterministic=True)
    plan('a16',[transfer(name+'_'+mode+('_probe' if probe else ''),t,bank,r,
                         spatial=True,growth=name!='static',steps=80,source=f'a15/s_{name}{bank}.pt',
                         fixed=mode=='fixed',neighborhood=mode,probe=probe,moments=True)
                 for bank in range(3) for r in range(3) for t in ['c10','c11']
                 for name in ('static','frequency') for mode in ['full','near','random','fixed']
                 for probe in [False,True]],deterministic=True)
    plan('p04',[transfer(name+'_'+str(int(aug))+'_'+('graph' if cg else 'eager'),
                         t,0,r,spatial=True,growth=name=='frequency',steps=160,
                         source=f'a15/s_{name}0.pt',capture=cg,aug=aug)
                 for r in [0,1] for t in ['c10','c11'] for name in ['static','frequency']
                 for aug in (False,True) for cg in (False,True)],deterministic=True)
    jobs=[]
    for spatial in [True,False]:
        name = 'static' if spatial else 'local'
        src='s_'+name
        jobs.append(dict(id=src,method='source',spatial=spatial,pyramid=True,growth=False,bank=0,
                         steps=600,aug=True,grow=[200,400],factory=dict(mode='frequency',audit=True)))
        jobs.extend(transfer(name,t,spatial=spatial,steps=80,source='p06/'+src+'.pt')
                    for t in ['c10','c11'])
    plan('p06',jobs,deterministic=True)
    jobs=[]
    for bank in range(3):
        for width in [64,48]:
            for method in ['static','frequency']:
                name=method+str(width)
                src='s_'+name+'_'+str(bank)
                jobs.append(dict(id=src,method='source',spatial=True,pyramid=True,width=width,
                                 growth=method!='static',bank=bank,steps=600,aug=True,grow=[200,400],
                                 factory=dict(mode='frequency',audit=True)))
                jobs.extend(transfer(name,t,bank,r,spatial=True,growth=method!='static',steps=80,
                                     source='a17/'+src+'.pt')
                            for t in ['c10','c11'] for r in range(3))
    plan('a17',jobs,deterministic=True)
    # Alternate output strides at equal RGB values, three timed repetitions and a warm-up.
    jobs=[]
    for rep in [-1,0,1,2]:
        for r in ([0] if rep<0 else range(3)):
            for t in (['c10'] if rep<0 else ['c10','c11']):
                for name in (['static'] if rep<0 else ['static','frequency']):
                    for contiguous in ([False,True] if (rep+r+int(t[1:])+(name=='frequency'))%2 else [True,False]):
                        jobs.append(transfer(name+('_c' if contiguous else '_base')+str(rep),t,0,r,
                                             spatial=True,growth=name=='frequency',steps=160,
                                             source=f'a15/s_{name}0.pt',contiguous=contiguous,aug=True))
    plan('p05',jobs,deterministic=True)
    jobs=[]
    for t in ['c10','c11']:
        jobs.extend(transfer(m,t) for m in ['linear_q4','cnn','cnn_aug'])
        jobs.extend(transfer('iv_grow' if g else 'iv_static',t,growth=g,source=f'h01/{int(g):05d}.pt')
                    for g in [False,True])
        jobs.extend(transfer('frequency_'+mode,t,spatial=True,growth=True,steps=160,
                             source='a15/s_frequency0.pt',control=mode,aug=mode!='discrete',
                             extra=160 if mode=='free' else 0)
                    for mode in ['randomize','discrete','free'])
    plan('p07',jobs,deterministic=True)
    plan('a18',[dict(id='s_late_frequency'+str(bank),method='source',spatial=True,
                     growth=True,bank=bank,steps=3000,stop_at=2000,aug=True,grow=[1000,2000],
                     factory=dict(mode='frequency',audit=True),
                     save_steps={'2000':f'a18/pre2_{bank}.ckpt'})
                for bank in range(3)],deterministic=True)
    plan('a19',[transfer(name+('_fixed' if fixed else '_st'),t,bank,r,
                         spatial=True,growth=name=='frequency',steps=160,aug=True,contiguous=True,
                         fixed=fixed,source=f'a14/s_early_{name}{bank}.pt')
                 for bank in range(3) for t in ['c10','c11'] for r in range(3)
                 for name in ['static','frequency'] for fixed in [False,True]],deterministic=True)
    jobs=[]
    for tag,src in [('standard','a14/s_early_frequency0.pt'),
                    ('pyr64','a17/s_frequency64_0.pt'),('pyr48','a17/s_frequency48_0.pt')]:
        for t in ['c10','c11']:
            for mode in ['st','fixed','free','randomize','discrete']:
                jobs.append(transfer(tag+'_'+mode,t,spatial=True,growth=True,steps=160,source=src,
                                     control=None if mode in ('st','fixed') else mode,aug=mode!='discrete',
                                     fixed=mode=='fixed',contiguous=True,extra=160 if mode=='free' else 0))
    plan('p08',jobs,deterministic=True)
    jobs=[]
    for bank in range(3):
        for mode in ['all','gradient','random']:
            src='s_'+mode+str(bank)
            jobs.append(dict(id=src,method='source',spatial=True,growth=True,bank=bank,
                             steps=3000,aug=True,grow=[1000,2000],resume=f'a18/pre2_{bank}.ckpt',guide=True,
                             factory=dict(mode='frequency',audit=True,placement=mode,placement_seed=1905)))
            jobs.extend(transfer(mode,t,bank,r,spatial=True,growth=True,steps=160,aug=True,
                                 contiguous=True,source='a20/'+src+'.pt')
                        for t in ['c10','c11'] for r in range(3))
    plan('a20',jobs,deterministic=True)
    for p,width in [('a21',48),('a22',64)]:
        jobs=[]
        for bank in range(3):
            for name in ['static','frequency']:
                src='s_'+name+str(bank)
                jobs.append(dict(id=src,method='source',spatial=True,pyramid=True,width=width,
                                 growth=name!='static',bank=bank,steps=3000,aug=True,grow=[200,400],
                                 factory=dict(mode='frequency',audit=True),save_steps={'3000':p+'/'+src+'.ckpt'}))
                jobs.extend(transfer(name+('_fixed' if fixed else '_st'),t,bank,r,spatial=True,
                                     growth=name=='frequency',steps=160,aug=True,contiguous=True,
                                     fixed=fixed,source=p+'/'+src+'.pt')
                            for t in ['c10','c11'] for r in range(3) for fixed in [False,True])
        plan(p,jobs,deterministic=True)
    jobs=[]
    for width in [48,64]:
        for method in ['static','frequency']:
            name=method+str(width)
            src='s_'+name
            jobs.append(dict(id=src,method='source',spatial=False,pyramid=True,width=width,
                             growth=method!='static',bank=0,steps=600,aug=True,grow=[200,400],
                             factory=dict(mode='frequency',audit=True),save_steps={'600':'b09/'+src+'.ckpt'}))
            jobs.extend(transfer(name,t,0,0,spatial=False,growth=method!='static',steps=160,
                                 aug=True,contiguous=True,source='b09/'+src+'.pt') for t in ['c10','c11'])
    plan('b09',jobs,deterministic=True)
    for p,modes in [('a23',['observe']),('a24',['last','modal'])]:
        plan(p,[transfer(name+'_'+mode,t,bank,r,spatial=True,growth=name=='frequency',steps=160,
                         source=f'a21/s_{name}{bank}.pt',aug=True,contiguous=True,window=mode,
                         window_state=f'a23/{name}_{t}_{bank}_{r}.ckpt')
                for bank in range(3) for t in ['c10','c11'] for r in range(3)
                for name in ['static','frequency'] for mode in modes],deterministic=True)
    jobs=[]
    for bank in range(3):
        src='s_shared_gradient'+str(bank)
        jobs.append(dict(id=src,method='source',spatial=True,growth=True,bank=bank,
                         steps=3000,aug=True,grow=[1000,2000],resume=f'a18/pre2_{bank}.ckpt',guide=True,
                         factory=dict(mode='frequency',audit=True,placement='shared_gradient',placement_seed=1905)))
        jobs.extend(transfer('shared_gradient',t,bank,r,spatial=True,growth=True,steps=160,aug=True,
                             contiguous=True,source='a25/'+src+'.pt')
                    for t in ['c10','c11'] for r in range(3))
    plan('a25',jobs,deterministic=True)
    jobs=[]
    for bank in range(3):
        for method in ['static','frequency']:
            name='local_'+method
            src='s_'+name+str(bank)
            jobs.append(dict(id=src,method='source',spatial=False,pyramid=True,width=64,
                             growth=method!='static',bank=bank,steps=3000,aug=True,grow=[200,400],
                             factory=dict(mode='frequency',audit=True),
                             resume=f'b09/s_{method}64.ckpt' if bank==0 else None))
            jobs.extend(transfer(name,t,bank,r,spatial=False,growth=method!='static',steps=160,
                                 aug=True,contiguous=True,source='b10/'+src+'.pt')
                        for t in ['c10','c11'] for r in range(3))
    plan('b10',jobs,deterministic=True)
    jobs=[]
    for tag,src in [('pyr48','a21/s_frequency0.pt'),('pyr64','a22/s_frequency0.pt'),
                    ('local64','b10/s_local_frequency0.pt')]:
        for mode in (['st'] if tag=='local64' else ['st','fixed','discrete','free','randomize']):
            j=dict(id=tag+'_'+mode,source=src,steps=512,method='shape',epochs=True,bank=0,
                   fixed=mode=='fixed',control=mode if mode in ('free','discrete','randomize') else None,
                   aug=mode!='discrete',contiguous=True,extra=512 if mode=='free' else 0)
            if mode not in ('fixed','discrete'):
                j['finish']='modal'
            jobs.append(j)
    jobs.extend(dict(id=m,method=m,source=f'h01/{int(m=="iv_grow"):05d}.pt')
                for m in ['cnn','cnn_aug','iv_static','iv_grow','linear_q4'])
    plan('p09',jobs,entry='trainer_capacity.py',deterministic=True)
    for p,modes in [('a26',['observe']),('a27',['last','modal'])]:
        plan(p,[transfer(name+'_'+mode,t,bank,r,spatial=True,growth=name=='frequency',steps=160,
                         source=f'a22/s_{name}{bank}.pt',aug=True,contiguous=True,window=mode,
                         window_state=f'a26/{name}_{t}_{bank}_{r}.ckpt')
                for bank in range(3) for t in ['c10','c11'] for r in range(3)
                for name in ['static','frequency'] for mode in modes],deterministic=True)
    for p,width,finish in [('b11',64,'modal'),('b12',48,'modal'),('b13',64,None)]:
        jobs=[]
        for bank in range(3):
            for method in ['static','frequency']:
                name='local_'+method
                src='s_'+name+str(bank)
                if p!='b11':
                    jobs.append(dict(id=src,method='source',spatial=False,pyramid=p!='b13',width=width,
                                     growth=method!='static',bank=bank,steps=3000,aug=True,grow=[200,400],
                                     factory=dict(mode='frequency',audit=True),
                                     resume=f'b09/s_{method}48.ckpt' if bank==0 and p=='b12' else None))
                jobs.extend(transfer(name,t,bank,r,spatial=False,growth=method!='static',steps=160,
                                     aug=True,contiguous=True,source=('b10' if p=='b11' else p)+'/'+src+'.pt',
                                     finish=finish)
                            for t in ['c10','c11'] for r in range(3))
        plan(p,jobs,deterministic=True)
    plan('a28',[transfer(name+'_modal',t,bank,r,spatial=True,growth=name=='frequency',
                         source=f'a14/s_early_{name}{bank}.pt',steps=160,aug=True,
                         contiguous=True,finish='modal')
                for bank in range(3) for t in ['c10','c11'] for r in range(3)
                for name in ['static','frequency']],deterministic=True)
    plan('b14',[transfer('local_'+name,t,bank,r,spatial=False,growth=name=='frequency',
                         source=f'b13/s_local_{name}{bank}.pt',steps=160,aug=True,
                         contiguous=True,finish='modal')
                for bank in range(3) for t in ['c10','c11'] for r in range(3)
                for name in ['static','frequency']],deterministic=True)
