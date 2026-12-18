"""Cross-check the selected bank against teacher and operator manifests."""
import argparse
import csv
import sys
from pathlib import Path
from .analyze import FP8
from .check_series import read
from .ablation import summary


def rows(root,partial):
    inputs={(row['layer'],row['split']):row for row in read(root/'teacher_all.json')}
    assert len(inputs)==120
    registry=read(root/'banks_all_K176_q4x131_0_40.json')
    assert len(registry)==40 or partial
    expected={r['layer']:r for r in read(Path(__file__).with_name('selection.json'))['layers']['176']}
    for layer in range(len(registry)):
        m=registry[str(layer)]
        name=f'L{layer:02}_K176_S2_R0_all_q4x131'
        b=read(root/f'bank_{name}.json')
        if layer in expected:
            assert expected[layer]['sha256']==b['sha256']
        for split,start,n in [('train',100000,8),('calibration',200000,4),('dev',300000,4)]:
            ref=inputs[layer,split]
            data=b['inputs'][split]
            assert data['docs']==list(map(str,range(start,start+n)))
            assert data['sha256']==ref['sha256'] and data['tokens']==ref['tokens']
            assert ref['identity_max_abs']==0
        assert b['freq']==inputs[layer,'train']['counts']
        assert len(set(b['centers']))==176
        assert len(b['ids'])==len(b['coef'])==256
        assert all(len(set(pair))==2 and 0<=min(pair)<=max(pair)<176 for pair in b['ids'])
        assert all(b['ids'][e][0]==i for i,e in enumerate(b['centers']))
        assert b['trainable']==176*512+256*2
        assert b['identity']['expert_nmse']<.001
        payload=3*512*2048*(131*4+45*3)//8+3*512*2048*176//128*2+4*176*512+12*256*2
        assert payload==sum(b['payload'].values())==m['payload']
        assert m['sha256']==b['sha256'] and m['path']==b['path']
        assert payload<=m['bytes']==b['bytes']<=FP8//3
        assert m['dev']==b['trained']['moe_nmse']
        yield dict(**summary(b),serialized=m['bytes'],file_ratio=FP8/m['bytes'],
                   trainable=b['trainable'],seconds=b['train_seconds'],
                   allocated=b['allocated'],reserved=b['reserved'],step_delta=m['dev']-b['initial']['moe_nmse'],
                   expert_p99=b['trained']['p99_expert_nmse'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    data=list(rows(a.root,a.partial))
    out=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    out.writeheader()
    out.writerows(data)
