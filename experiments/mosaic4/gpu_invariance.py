"""Fixed diagnostic interventions on validation only. No fitting or selection."""
from pathlib import Path
import json
import random
import torch
import graph
import controls


def permute(x,order):
    # Order patches by quadrant, then by row and column within the quadrant.
    patches=x.reshape(-1,3,2,4,4,2,4,4).permute(0,2,5,3,6,1,4,7).reshape(-1,64,3,4,4)
    return patches[:,order].reshape(-1,2,2,4,4,3,4,4).permute(0,5,1,3,6,2,4,7).reshape(-1,3,32,32)


def model(ck):
    if 'lib' in ck:
        program=graph.Program(ck['lib'],[ck['map']]).cuda()
        def apply(x):
            f=program(x,ck['w'])[0]
            return f,graph.predict(f,ck['head'])
        return apply
    if ck['method']=='linear_q4':
        return lambda x: (x.flatten(1),controls.predict_q4(x,**ck['state_dict']))
    net=controls.cnn(5).cuda().to(memory_format=torch.channels_last).eval()
    net.load_state_dict(ck['state_dict'])
    def apply(x):
        f=net[:-1](x)
        return f,net[-1](f)
    return apply


@torch.no_grad()
def evaluate(bank,manifest,take):
    rng=random.Random(4021)
    within=sum([rng.sample(range(j*16,(j+1)*16),16) for j in range(4)],[])
    across=rng.sample(range(64),64)
    assert sorted(within)==sorted(across)==list(range(64))
    assert all(i//16==v//16 for i,v in enumerate(within))
    rows=[]
    for folder in ('a01','f02','h02'):
        for p in sorted(Path(folder).glob('[0-9]*.json')):
            job=json.loads(p.read_bytes())
            if job['k']!=100:
                continue
            task=manifest[job['task']]
            assert task['split']=='validation'
            x,y=take(bank,task,task['hold'])
            pred=model(torch.load(job['checkpoint'],map_location='cuda',weights_only=True))
            assert torch.equal(permute(x,list(range(64))),x)
            def apply(images):
                parts=list(zip(*(pred(b) for b in images.split(512))))
                return tuple(torch.cat(group) for group in parts)
            base,scores=apply(x)
            labels=scores.argmax(-1)
            row={k:job[k] for k in ('method','task','seed','support','k','checkpoint','n','correct')}
            row['replay_diff']=int((labels!=torch.tensor(job['pred'],device='cuda')).sum())
            for name,images in [('within',permute(x,within)),('across',permute(x,across)),
                                ('rb',x[:,[2,1,0]]),('gray',x.mean(1,keepdim=True).expand_as(x).contiguous())]:
                f,s=apply(images)
                changed=s.argmax(-1)
                row[name]=dict(correct=int((changed==y).sum()),changed=int((changed!=labels).sum()),
                               max_feature_error=float((f-base).abs().max()),max_logit_error=float((s-scores).abs().max()),
                               pred=changed.tolist())
            rows.append(row)
            print(p,row['replay_diff'],row['within']['changed'])
    assert len(rows)==156
    return dict(within=within,across=across,seed=4021,rows=rows)
