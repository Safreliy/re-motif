"""Paired training capture benchmark on source labels, no changes to primary runs."""
import math
import time
import torch
import torch.nn.functional as F
import controls


def captured(x,y,classes,seed,*,steps=400,batch=128):
    torch.manual_seed(seed)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    model=controls.cnn(classes).to(x.device,memory_format=torch.channels_last)
    rates=torch.tensor([.0015*(1+math.cos(math.pi*i/steps)) for i in range(steps)],device=x.device)
    rate=rates[0].clone()
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=.01,fused=True,capturable=True)
    x=x.contiguous(memory_format=torch.channels_last)
    # Keep exactly the same random draw calls as the uncaptured loop.
    indices=torch.stack([torch.randint(len(x),(batch,),generator=gen,device=x.device)
                         for _ in range(steps)])
    ix=indices[0].clone()

    def step():
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x[ix]),y[ix]).backward()
        opt.step()

    side=torch.cuda.Stream()
    torch.cuda.synchronize()
    with torch.cuda.stream(side):
        for i in range(4):
            ix.copy_(indices[i])
            rate.copy_(rates[i])
            step()
    torch.cuda.synchronize()
    t=time.perf_counter()
    replay=torch.cuda.CUDAGraph()
    with torch.cuda.graph(replay,stream=side):
        step()
    torch.cuda.synchronize()
    setup=time.perf_counter()-t
    for i in range(4,steps):
        ix.copy_(indices[i])
        rate.copy_(rates[i])
        replay.replay()
    torch.cuda.synchronize()
    assert model[1].num_batches_tracked.item()==steps
    return model.eval(),setup


def profile(bank,manifest,take):
    rows=[]
    for task_id in range(10):
        task=manifest[f'c{task_id:02d}']
        x,y=take(bank,task,[r[:100] for r in task['support']['0']])
        xt,yt=take(bank,task,task['hold'])
        times={}
        preds={}
        for method in (['capture','eager'] if task_id%2 else ['eager','capture']):
            torch.cuda.synchronize()
            start=time.perf_counter()
            if method=='capture':
                model,setup=captured(x,y,5,task_id)
            else:
                model=controls.train_cnn(x,y,5,task_id)
            torch.cuda.synchronize()
            times[method]=time.perf_counter()-start
            with torch.no_grad():
                preds[method]=model(xt)
        row=dict(task=task_id,seconds=times,capture_s=setup,n=len(yt),
                 correct={k:int((v.argmax(1)==yt).sum()) for k,v in preds.items()},
                 max_abs=float((preds['eager']-preds['capture']).abs().max()),
                 disagree=int((preds['eager'].argmax(1)!=preds['capture'].argmax(1)).sum()))
        rows.append(row)
        print(row)
    return rows


@torch.no_grad()
def compare_maps(bank,manifest,take):
    """Time full searches including compilation and capture. Compare identical FP32 batches."""
    import graph,search
    rows=[]
    reference=search.features

    def captured_features(lib,w,maps,x,batch=256):
        program=graph.Program(lib,maps).to(x.device)
        # Capture each exact batch shape once. No padding or precision changes.
        results=[]
        cache={}
        for part in x.split(batch):
            if len(part) not in cache:
                a=part.clone()
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    program(a,w)
                torch.cuda.current_stream().wait_stream(stream)
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    out=program(a,w)
                cache[len(part)]=(a,out,g)
            a,out,g=cache[len(part)]
            a.copy_(part)
            g.replay()
            results.append(out.clone())
        return torch.cat(results,dim=1)

    for folder,mode in [('b01','free'),('f01','spatial'),('h01','dag')]:
        for index in range(10):
            ck=torch.load(f'{folder}/{index:05d}.pt',weights_only=True)
            lib,w=ck['lib'],ck['w'].cuda()
            for k in (100,400):
                task=manifest[f'c{index:02d}']
                x,y=take(bank,task,[r[:k] for r in task['fit']])
                info={}
                results={}
                for method in (['capture','eager'] if index%2 else ['eager','capture']):
                    search.features=captured_features if method=='capture' else reference
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    try:
                        g,h,log=search.adapt(lib,w,x,y,5,index,mode=mode)
                    finally:
                        search.features=reference
                    torch.cuda.synchronize()
                    info[method]=dict(seconds=time.perf_counter()-start,winner=log['winner'],
                                      scores=log['correct'],peak_bytes=torch.cuda.max_memory_allocated())
                    results[method]=graph.predict(reference(lib,w,[g],x)[0],h)
                delta=results['capture']-results['eager']
                votes=[p.argmax(1) for p in results.values()]
                row=dict(mode=mode,index=index,k=k,n=len(x),timings=info,max_abs=delta.abs().max().item(),
                         disagree=(votes[0]!=votes[1]).sum().item())
                rows.append(row)
                print(mode,index,k,row['disagree'])
    return rows
