"""Recompute the selection rule and graph storage checks for the D train receipt."""
import sys,json,math
from pathlib import Path
from check_s import require,sha

def check(raw):
    require(sha(raw)=='9e85db5ed1a2312eba4ee8a2ff8fb12044ccb2f9f5a6f544186e7ade8db6ec35','case')
    receipt=json.loads(raw)
    require(receipt['plan_sha256']=='ce798af6d0bc5a1c146d807bb046b5e62730ce3c3be81412668f0e8469e8cd3d','plan')
    row=receipt['row']
    require(row['input_sha256']=='94c70a8bc08b2f896ef319e1189ed7d9db9301ae7c25f850758fe76556ed38ad','dev')
    require(row['tokens']==6*127 and row['stop']=='fixed','distillation census')
    trained=row['trained']
    require(set(trained)=={'shared','private_copy','no_bank'},'arms')
    require(trained['shared']['checkpoints']==trained['private_copy']['checkpoints'],'copy KL')
    for arm,a in trained.items():
        cp=a['checkpoints']
        require([x['step'] for x in cp]==[16,32,64] and a['updates']==64,'schedule')
        require(all(math.isfinite(x['validation_top32_kl']) for x in cp),'finite KL')
        best=min(cp,key=lambda x:(x['validation_top32_kl'],x['step']))
        require(best['step']==a['selected_step'],'KL selection')
        links=a['bank_links']
        expected={(l,t) for l in [0,24] for t in ('gate','up','down')} if arm!='no_bank' else set()
        require(len(links)==len(expected) and {(x['layer'],x['tensor']) for x in links}==expected,'linked matrices')
        require(all(x['nbytes']==30*2048*2 and x['same_storage'] is (arm=='shared') for x in links),'storage')
        require(a['connector_parameters']==3*2048*64+60 and a['connector_bytes']==4*a['connector_parameters'],'connector')
        require((a['copied_bank_bytes']>0)==(arm=='private_copy'),'copy')
        print(arm,'selected',best['step'],'KL',best['validation_top32_kl'],'extra tensor bytes',
              a['connector_bytes']+a['candidate_ids_bytes']+a['copied_bank_bytes'],'checkpoint',a['checkpoint_sha256'])

if __name__=='__main__':
    check(Path(sys.argv[1]).read_bytes())
