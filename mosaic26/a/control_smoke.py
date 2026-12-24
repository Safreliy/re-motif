"""Reproduce initialization and paired CPU diagnostics using a temporary directory."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import torch
from .control import LM,Control,fingerprint,launch,options
from .control_check import compare


def check(data):
    torch.set_num_threads(2)
    cfg = dict(kind='spec',d=512,layers=10,length=256,halves=True)
    torch.manual_seed(25)
    model = LM(**cfg)
    torch.manual_seed(25)
    shadow = Control(**cfg)
    assert list(model.state_dict())==list(shadow.state_dict())
    assert all(torch.equal(x,y) for x,y in zip(model.state_dict().values(),shadow.state_dict().values(),strict=True))
    result = dict(params=sum(p.numel() for p in model.parameters()),initial=fingerprint(model),
                  shadow=fingerprint(shadow),torch=str(torch.__version__))
    assert result['initial']==result['shadow']
    del model,shadow
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref,alt,resume = (root/name for name in ('ref','alt','resume'))
        flags = ['--device','cpu','--kinds','spec','--halves','--steps','36','--interval','3',
                 '--batch','2','--docs','1','--d','64','--layers','2','--length','64','--save','12']
        subprocess.run([sys.executable,'-B','-m','mosaic26.b.train',str(data),str(ref),
                        '--cal',str(data),*flags],check=True,stdout=subprocess.DEVNULL)
        original = sys.argv
        try:
            sys.argv = ['control',str(data),str(alt),'--cal',str(data)]
            a = options()
        finally:
            sys.argv = original
        a.device,a.steps,a.interval,a.batch,a.docs = 'cpu',36,3,2,1
        a.d,a.layers,a.length,a.save = 64,2,64,12
        launch(a)
        result['tiny'] = compare(ref/'spec-25.jsonl',alt/'spec-25.jsonl')
        assert all(all(v.values()) for v in result['tiny']['early'].values())
        assert result['tiny']['first_equal']==2
        resume.mkdir()
        shutil.copyfile(alt/'spec-25.resume',resume/'spec-25.resume')
        a.resume,a.out = True,resume
        launch(a)
        left,right = [torch.load(p/'spec-25.pt',weights_only=True)['model'] for p in (alt,resume)]
        assert all(torch.equal(v,right[k]) for k,v in left.items())
        result['resume_exact']=True
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(check(args.data),indent=2)+'\n')
