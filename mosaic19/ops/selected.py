"""Dispatch only after matched pilot measurements on 0,3,20,37."""
from pathlib import Path
import json,sys,subprocess
from mosaic19.bank.select import choose

root=Path('summaries')
def read(name):
    return json.loads((root/name).read_bytes())
def run(module,*args):
    subprocess.run([sys.executable,'-u','-m','mosaic19.'+module,*map(str,args)],check=True)

def main(action):
    choice=choose(root)
    k=choice['winner']
    q={176:131,192:80}[k]
    suffix=f'K{k}_S2_R0_all_q4x{q}'
    if action=='select':
        for layer in (0,20):
            for count,high in [(176,131),(192,80)]:
                name=f'L{layer:02}_K{count}_S2_R0_all_q4x{high}.json'
                log=read('bank_'+name)
                packed=read('packed_bank_'+name)
                assert packed['bank_sha256']==log['sha256']
                assert packed['dev_sha256']==log['inputs']['dev']['sha256']
                assert len(packed['timings']) and all(t['rel_l2']<0.01 for t in packed['timings'])
        assert len(read('teacher_all.json'))==120
        print(choice['scores'],k,q)
        (root/'ops_selection.json').write_text(json.dumps(choice))
        return
    assert read('ops_selection.json')['winner']==k
    if action=='train':
        run('bank.all_layers','--layers','0:40','--k',k,'--q4',q)
    elif action in ('full','depth','prefix','dp'):
        run('model19.plans',k,action)
        args=['--limit',17,'--sql'] if action in ('full','dp') else []
        run('model19.network','--plan',f'runs/{action}{k}.json','--tag',f'{action}{k}','--prose','prose/data/dev.jsonl',*args)
    elif action=='inference':
        run('inference.run','--bank',suffix,*sys.argv[2:])
    elif action=='changed':
        run('model19.capture','--layers',20,'--tag',f'changed{k}','--output',f'data/changed{k}','--prefix',
            f'0=runs/bank/L00_{suffix}.pt',f'3=runs/bank/L03_{suffix}.pt')
    elif action=='refit':
        run('bank.refit',k)
    elif action=='check_refit':
        result=read(f'refit_{k}.json')
        for tag,key in [('initial','all'),('extra','extra'),('refit','refit')]:
            assert result['sha'][tag]==read(f'bank_L20_K{k}_S2_R0_{key}_q4x{q}.json')['sha256']
    else: raise ValueError(action)
if __name__=='__main__': main(sys.argv[1])
