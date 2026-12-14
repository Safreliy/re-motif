"""Audit controlled second-generation intervention from late source checkpoints."""
from pathlib import Path
import json,sys

def read(root,p,name):
    return json.loads((root/p/(name+'.json')).read_bytes())

def verify(root):
    result={}
    for b in range(3):
        ref=read(root,'a14',f's_late_frequency{b}')
        prefix=read(root,'a18',f's_late_frequency{b}')
        pre=[prefix['final_sha'],prefix['map_sha']]
        assert pre==ref['lineage'][1]['before_sha']
        for key in ['trials','accepted','before','after']:
            assert prefix['lineage'][0][key]==ref['lineage'][0][key]
        assert all(a['hold_ce']==b0['hold_ce'] and a['train_loss']==b0['train_loss']
                   for a,b0 in zip(prefix['history'],ref['history']))
        for mode in ['all','gradient','random']:
            fresh=read(root,'a20',f's_{mode}{b}')
            g=fresh['lineage'][1]
            assert g['before_sha']==pre and g['guide_images']==800
            assert all(ref[k]==fresh[k] for k in ['sampled_sha','aug_sha','head_sha'])
            if mode=='all':
                assert fresh['final_sha']==ref['final_sha']
            result[f'{mode}{b}']=dict(accepted=g['accepted'],before=g['before'],after=g['after'],
                                      source_ce=fresh['history'][-1]['hold_ce'])
    return result

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=1))
