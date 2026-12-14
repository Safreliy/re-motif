"""Benchmark graph features on source training data with matched inputs."""
import time
import torch
import graph
import library


def benchmark(x):
    lib,w = library.base(1)
    w = w.to(x.device)
    maps = [library.make_map(lib,i) for i in range(32)]
    records=[]
    for pack,batch in [(1,128),(4,128),(8,128),(8,256),(16,256),(32,256),(16,512)]:
        t = time.perf_counter()
        p = graph.Program(lib,maps[:pack]).to(x.device)
        torch.cuda.synchronize()
        compile_s = time.perf_counter()-t
        torch.backends.cuda.matmul.allow_tf32=False
        gold = p(x[:batch],w)
        for precision, layout, capture, streams in [
                ('fp32','nchw',False,1), ('fp32','nhwc',False,1),
                ('tf32','nchw',False,1), ('bf16','nchw',False,1),
                ('fp32','nchw',True,1), ('fp32','nchw',False,2)]:
            a=x[:batch]
            if layout=='nhwc':
                a=a.contiguous(memory_format=torch.channels_last)
            torch.backends.cuda.matmul.allow_tf32=precision=='tf32'
            pool = [torch.cuda.Stream() for _ in range(streams)]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                for stream in pool:
                    with torch.cuda.stream(stream):
                        for _ in range(5):
                            out=p(a,w)
                torch.cuda.synchronize()
                if capture:
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=pool[0]):
                        out=p(a,w)
                    g.replay()
                    torch.cuda.synchronize()
                delta = (gold-out).abs()
                max_abs=delta.max().item()
                rel_l2=(delta.norm()/gold.norm()).item()
                init=time.perf_counter()-start
                count = max(24, 256//pack)
                start=time.perf_counter()
                for i in range(count):
                    if capture:
                        g.replay()
                    else:
                        with torch.cuda.stream(pool[i%streams]):
                            p(a,w)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-start
            records.append(dict(pack=pack,batch=batch,layout=layout,precision=precision,
                                capture=capture,streams=streams,compile_s=compile_s,
                                warmup_capture_s=init,seconds=elapsed,iters=count,
                                max_abs=max_abs,rel_l2=rel_l2,
                                peak_bytes=torch.cuda.max_memory_allocated(),
                                map_images_s=count*pack*batch/elapsed))
            print(records[-1])
            if capture:
                del g
    torch.backends.cuda.matmul.allow_tf32=False
    return records


@torch.no_grad()
def adaptation(bank,manifest,take):
    """Numerical diagnostics on source only. Ridge always evaluated at FP32."""
    import search
    records=[]
    original=search.features
    for index in range(10):
        ck=torch.load(f'b01/{index:05d}.pt',weights_only=True)
        lib,w=ck['lib'],ck['w'].cuda()
        for task_id in range(10):
            task=manifest[f'c{task_id:02d}']
            x,y=take(bank,task,[r[:100] for r in task['fit']])
            for pack,batch,precision in [(8,256,'fp32'),(4,128,'fp32'),(16,256,'fp32'),
                                         (32,512,'fp32'),(8,256,'bf16'),(8,256,'tf32')]:
                def features(*args,**kwargs):
                    torch.backends.cuda.matmul.allow_tf32=precision=='tf32'
                    try:
                        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
                            return original(*args,**kwargs)
                    finally:
                        torch.backends.cuda.matmul.allow_tf32=False
                search.features=features
                torch.cuda.synchronize()
                start=time.perf_counter()
                try:
                    g,h,log=search.adapt(lib,w,x,y,5,100000*(index//2)+task_id,
                                         pack=pack,batch=batch)
                    torch.cuda.synchronize()
                finally:
                    search.features=original
                elapsed=time.perf_counter()-start
                pred=graph.predict(original(lib,w,[g],x)[0],h).argmax(1)
                if (pack,batch,precision)==(8,256,'fp32'):
                    reference=pred
                    winner=log['winner']
                records.append(dict(index=index,task=task_id,pack=pack,batch=batch,
                                    precision=precision,seconds=elapsed,winner=log['winner'],
                                    changed=winner!=log['winner'],disagree=(pred!=reference).sum().item(),
                                    n=len(x),candidates_h=32*3600/elapsed))
            print(index,task_id,len(records))
    return records
