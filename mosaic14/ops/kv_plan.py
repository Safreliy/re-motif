"""Separate GPU processes, matched prompts and counterbalanced order."""
from extend import DATA, add, save


def bench(name, run, batch, *, pack=False, dtype='bfloat16', pilot=False):
    args=['-m','src.bench','--run','raw/'+run,'--data',DATA,'--out','raw/'+name+'.json',
          '--device','cuda','--dtype',dtype,'--batch',str(batch),'--prompt','128',
          '--decode','32','--warmup','5','--repeats','5' if pilot else '20']
    if pack:
        args.append('--pack')
    add(name,args)


def smoke():
    bench('kv_pilot_bf16','c_slow_223',1,pack=True,pilot=True)
    bench('kv_pilot_fp32','c_slow_223',16,pack=True,pilot=True,dtype='float32')


def series(names,dtype):
    cases=[(n,False) for n in names]+[(n,True) for n in names if n in ('c_fixed','c_slow')]
    for round_id in range(2):
        for batch in (1,16):
            order=cases[::-1] if (batch==16)^bool(round_id) else cases
            for name,pack in order:
                label=name+('_packed' if pack else '')
                bench(f'kv_{label}_101_{dtype}_b{batch}_r{round_id}',name+'_101',batch,pack=pack,dtype=dtype)


if __name__=='__main__':
    smoke()
    save()
