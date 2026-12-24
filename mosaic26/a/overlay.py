"""L00 routed expert surrogate, independently loadable without XXV."""
import torch
from torch import nn


class Overlay(nn.Module):
    layer = 0

    def __init__(self,path):
        super().__init__()
        ckpt = torch.load(path,weights_only=True,map_location='cpu')
        self.ids = ckpt['ids']
        self.mode = ckpt['mode']
        self.seed = ckpt['seed']
        for name in ('weight','links','index'):
            self.register_buffer(name,ckpt['params'][name])
        assert self.weight.shape == (252,768) and self.index.shape == self.links.shape == (4,228)
        assert self.ids == [143,72,83,64]

    def forward(self,x,expert):
        c = self.ids.index(int(expert))
        w = self.weight[self.index[c]]
        h = (x @ w[:,:384].T).relu().square()
        return (h*self.links[c]) @ w[:,384:]
