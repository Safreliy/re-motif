"""Ordinary separable residual CNN controls. No motif addressing."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn import functional as F
from model import Mosaic
from model.retention import seal, recall

def build(config,seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return Plain(seed,**config)

def restore(payload):
    m=build(payload['config'],payload['seed'])
    for name,r in payload['tasks'].items():
        m.add_task(name,r['classes'],r['seed'])
    m.versions=deepcopy(payload.get('versions',{}))
    m.load_state_dict(payload['state'])
    return m

class Plain(nn.Module):
    anchor=Mosaic.anchor
    protect=Mosaic.protect
    head=Mosaic.head
    forward=Mosaic.forward
    seal=seal
    recall=recall
    def __init__(self,seed,width=64,levels=6,inner='plain'):
        super().__init__()
        assert inner in ('plain','deep')
        self.config=dict(width=width,levels=levels,inner=inner)
        self.seed,self.inner,self.width=seed,inner,width
        self.patch=nn.Sequential(nn.Conv2d(3,width,2,2,bias=False),nn.BatchNorm2d(width),nn.SiLU())
        def spatial():
            return nn.Conv2d(width,width,3,1,1,groups=width,bias=False)
        self.spatial=nn.ModuleList(spatial() if inner=='plain' else
            nn.Sequential(spatial(),nn.SiLU(),spatial(),nn.SiLU(),spatial()) for _ in range(levels))
        self.mix=nn.ModuleList(nn.Sequential(nn.Conv2d(width,width,1,bias=False),
                                         nn.BatchNorm2d(width)) for _ in range(levels))
        self.tasks={}
        self.heads=nn.ModuleDict()
        self.versions={}
        self._pending=None
    def add_task(self,name,nclasses,seed):
        assert name not in self.tasks and len(self.tasks)<24
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            h=nn.Linear(self.width*4,nclasses)
        self.heads[name]=h.to(self.patch[0].weight)
        self.tasks[name]=dict(classes=nclasses,seed=seed)
        return self
    def features(self,x,t):
        x=self.patch(x)
        for i,(spatial,mix) in enumerate(zip(self.spatial,self.mix)):
            if i==2: x=F.avg_pool2d(x,2)
            x=F.silu(x+mix(spatial(x)))
        return F.avg_pool2d(x,4).flatten(1)
    def proposals(self,t,count,*args,**kwargs):
        assert count==0
        return []
    def apply_proposal(self,t,p):
        assert p is None
    commit_proposal=apply_proposal
    def export(self):
        return dict(seed=self.seed,config=self.config.copy(),tasks=deepcopy(self.tasks),
                    versions=deepcopy(self.versions),
                    state={k:v.detach().to('cpu',copy=True) for k,v in self.state_dict().items()})
