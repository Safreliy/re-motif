"""XXVI byte LM. Attention and tied head adapted from XXV c/pilot.py."""
import torch
from torch import nn
import torch.nn.functional as F


class FF(nn.Module):
    def __init__(self,d,kind,depth,link,reuse,scale,halves):
        super().__init__()
        assert kind in ('dense','moe','wide','mid','tree','spec','full')
        assert depth in (1,2,4) and link in ('sum','residual','gated')
        self.kind,self.depth,self.link,self.reuse=kind,depth,link,reuse
        # Keep attention, residual and layer count fixed across FF budgets.
        assert d%64==0 and scale in (32,38,48)
        assert kind!='wide' or scale==38
        size=7*d if kind=='wide' else {32:65,38:82,48:114}[scale]*d//16
        assert size%4==0
        self.halves=halves and kind in ("spec","full")
        if kind!='dense':
            self.router=nn.Linear(d,4,bias=False)
        if kind in ('mid','tree','spec','full'):
            self.recipe=nn.Parameter(torch.randn(4,12)*.5+1)
            w={32:9,38:11,48:14}[scale]*d//32
            if kind in ('tree','full'):
                w={32:8,38:10,48:13}[scale]*d//32
                self.node=nn.Linear(w,w,bias=False)
                # Reallocate freed channels to the four private projections.
                size-=d//16 if scale!=48 else d//8
            self.shared=12*w
            if kind in ('spec','full'):
                from mosaic26.a.policy import Specialize
                if self.halves:
                    from mosaic26.a.halves import Halves
                    self.spec=Halves()
                else:
                    self.spec=Specialize()
        self.up=nn.Linear(d,size,bias=False)
        self.down=nn.Linear(size,d,bias=False)

    def bank(self,z):
        b=z[...,:self.shared].unflatten(-1,(12,-1))
        if hasattr(self,'node') and self.depth:
            groups=list(b.unbind(-2))
            h=groups[0]
            for i in range(self.depth):
                left=h+groups[i+1]
                h=F.silu(self.node(left))
                if self.link=='residual':
                    h=h+left
                elif self.link=='gated':
                    h=h*left.sigmoid()
                groups[8+i]=groups[8+i]+h
            b=torch.stack(groups,-2)
        return b.flatten(-2).unflatten(-1,(24,-1)) if self.halves else b

    def forward(self,x):
        z=F.silu(self.up(x))
        if self.kind=='dense':
            return self.down(z),0
        scores=self.router(x).float()
        values,ids=scores.topk(2)
        mixture=values.softmax(-1)
        gate=torch.zeros_like(scores).scatter(-1,ids,mixture)
        self.load=(gate.detach()>0).float().mean((0,1))/2
        balance=4*(self.load*scores.softmax(-1).mean((0,1))).sum()
        if hasattr(self,'recipe'):
            recipe=self.spec(self.recipe) if hasattr(self,'spec') else self.recipe
            from mosaic26.e.reuse import routed_shared
            shared=routed_shared(self,x,z,ids,mixture,recipe)
            private=z[...,self.shared:]
        else:
            private=z
        r=private.unflatten(-1,(4,-1))*(gate*2).to(z.dtype).unsqueeze(-1)
        out=r.flatten(-2)
        if hasattr(self,'recipe'):
            out=torch.cat((shared.flatten(-2),out),-1)
        return self.down(out),balance

class Block(nn.Module):
    def __init__(self,d,kind,depth,link,reuse,scale,halves):
        super().__init__()
        self.ln=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,3*d,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.pre=nn.LayerNorm(d)
        self.ff=FF(d,kind,depth,link,reuse,scale,halves)

    def forward(self,x):
        q,k,v=[u.unflatten(-1,(-1,64)).transpose(1,2) for u in self.qkv(self.ln(x)).chunk(3,-1)]
        h=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(h.transpose(1,2).flatten(2))
        y,aux=self.ff(self.pre(x))
        return x+y,aux

class LM(nn.Module):
    def __init__(self,kind,d=512,layers=10,length=256,depth=2,link="sum",transfer=False,reuse=True,scale=38,halves=False):
        super().__init__()
        self.emb=nn.Embedding(256,d)
        self.pos=nn.Parameter(torch.randn(length,d)*.02)
        nn.init.normal_(self.emb.weight,std=.02)
        self.blocks=nn.ModuleList(Block(d,kind,depth,link,reuse,scale,halves) for _ in range(layers))
        self.norm=nn.LayerNorm(d)
        if transfer:
            from mosaic26.c.bank import install
            install(self,mode='shared_aligned' if transfer is True else transfer)

    def forward(self,t):
        x=self.emb(t)+self.pos[:t.size(1)]
        aux=0
        for layer in self.blocks:
            x,a=layer(x)
            aux=aux+a
        return F.linear(self.norm(x),self.emb.weight),aux/len(self.blocks)

    def update(self,opt,step,total):
        return [dict(layer=i,**event) for i,b in enumerate(self.blocks)
                if hasattr(b.ff,'spec')
                for event in b.ff.spec.update(b.ff.recipe,opt,step,total)]
