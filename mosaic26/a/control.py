"""Cal-only Spec25 counterfactual. Keep scoring, routing and mask edits, freeze delta at zero."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import torch
from mosaic26.b import train as trainer
from mosaic26.b.model import LM
from mosaic26.a import halves, policy
from mosaic26.e import reuse


class Control(LM):
    def block_delta(self):
        if getattr(self,'blocked',False):
            return
        for block in self.blocks:
            block.ff.spec.delta.register_hook(torch.zeros_like)
        self.blocked = True

    def update(self,opt,step,total):
        events = super().update(opt,step,total)
        if events:
            self.block_delta()
        return events

    def load_state_dict(self,state_dict,*args,**kwargs):
        result = super().load_state_dict(state_dict,*args,**kwargs)
        for b in self.blocks:
            if b.ff.spec.delta.count_nonzero():
                raise ValueError('Nonzero delta in diagnostic checkpoint')
        if any(b.ff.spec.mask.any() for b in self.blocks):
            self.block_delta()
        return result


def fingerprint(m):
    digest = hashlib.sha256()
    for key,value in m.state_dict().items():
        digest.update(key.encode()+b'\0')
        # Hash CPU tensor contents independently of container filenames.
        buffer = io.BytesIO()
        torch.save(value.contiguous(),buffer)
        digest.update(buffer.getbuffer())
    return digest.hexdigest()


def launch(a):
    a.out.mkdir(exist_ok=True,parents=True)
    if not a.resume and any(a.out.iterdir()):
        raise FileExistsError('Use an empty diagnostic output directory')
    x,tx = trainer.read(a.root,'train',a.device)
    y,ty = trainer.read(a.cal,'cal',a.device)
    modules = {'train.py':trainer.__file__, 'model.py':Path(trainer.__file__).with_name('model.py'),
               'mosaic26.a.halves':halves.__file__, 'mosaic26.a.policy':policy.__file__,
               'mosaic26.e.reuse':reuse.__file__, 'mosaic26.a.control':__file__}
    meta = dict(train_sha=tx,cal_sha=ty,torch_version=str(torch.__version__),
                args={k:str(v) for k,v in vars(a).items()},
                code={k:trainer.digest(Path(v)) for k,v in modules.items()},
                diagnostic='spec25_zero_delta_cal_only')
    def create(**cfg):
        model = Control(**cfg)
        if 'initial_sha' not in meta:
            meta['initial_sha'] = fingerprint(model)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(a.seed)
                reference = LM(**cfg)
                meta['reference_initial_sha'] = fingerprint(reference)
                if meta['initial_sha']!=meta['reference_initial_sha']:
                    raise ValueError('CPU initial states differ')
        return model
    original = trainer.LM
    try:
        trainer.LM = create
        trainer.train(a,'spec',x,y.view(-1,4097)[:a.docs],meta)
    finally:
        trainer.LM = original
    path = a.out/f'spec-{a.seed}.pt'
    saved = torch.load(path,map_location='cpu',weights_only=True)['model']
    for i in range(a.layers):
        key = f'blocks.{i}.ff.spec.'
        assert not saved[key+'delta'].count_nonzero()
        assert saved[key+'mask'].sum()==12
    with path.with_suffix('.jsonl').open('a') as stream:
        print(json.dumps(dict(diagnostic_complete=True,nonzero_deltas=0,
                              selected=12*a.layers,sha=trainer.digest(path))),file=stream)


def options():
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--cal',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.set_defaults(device='cuda',kinds=['spec'],link='sum',transfer=False,halves=True,
                   repeat=False,scale=38,depth=2,save=4000,steps=16000,batch=32,
                   length=256,d=512,layers=10,seed=25,interval=1000,docs=64,lr=.0006)
    return p.parse_args()


if __name__=='__main__':
    torch.set_num_threads(2)
    launch(options())
