"""CPU structural check of each eligible A combination in the measured runtime."""
import json
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from model import Config,Model


def check(cfg):
    torch.manual_seed(197)
    model=Model(Config(**dict(cfg['model'],seed=197,stage_norm='layer'))).eval()
    ffn=model.ffn
    x=torch.randn(2,9,256)+0.8
    results=[]
    for layer in range(6):
        a,b=ffn.routes[layer].chunk(2)
        with patch.object(F,'layer_norm',wraps=F.layer_norm) as norm:
            actual=ffn(x,layer)
        z=x+ffn.bank(x,a)
        expected=ffn.bank(F.layer_norm(z,(256,),eps=1e-6),b)
        rms=ffn.bank(F.rms_norm(z,(256,),eps=1e-6),b)
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
        if norm.call_count!=1 or torch.allclose(actual,rms):
            raise ValueError('LayerNorm intervention not active')
        results.append(dict(layer=layer,calls=norm.call_count,
                            max_abs_layer=float((actual-expected).abs().max()),
                            max_abs_rms=float((actual-rms).abs().max())))
    return dict(kind=ffn.kind,config=cfg,observed=ffn.graph()['stage_norm'],checks=results)


if __name__=='__main__':
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent/'plans/cfg'
    report=dict(torch=str(torch.__version__),device='cpu',cases={})
    with torch.inference_mode():
        for name in ('b_mixed','evo_loss','evo_gradient','evo_random'):
            cfg=json.loads((root/(name+'_197_0.0015.json')).read_text())
            cfg['model']['stage_norm']='layer'
            report['cases'][name]=check(cfg)
    print(json.dumps(report,indent=2))
