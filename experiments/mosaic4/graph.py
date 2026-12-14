"""Hard scalar DAG compiler. Structural work is on CPU."""
from collections import defaultdict
import torch
from torch import nn

ACTS = ('id','relu','tanh','silu')


def width(t):
    return len(t['out'] if 'nodes' in t else t['addr'])


def require(condition,msg):
    if not condition:
        raise ValueError(msg)


def check(lib,g,limit):
    n = g['n']
    require(type(n) is int and n>0,'arity')
    size = n
    spans = []
    for k,src in g['nodes']:
        require(type(k) is int and 0<=k<limit,'recursive or forward type')
        require(len(src)==lib[k]['n'],'input count')
        require(all(type(i) is int and 0<=i<size for i in src),'cycle or bad source')
        spans.append(range(size,size+width(lib[k])))
        size = spans[-1].stop
    require(g['out'] and all(type(i) is int and 0<=i<size for i in g['out']),'output')
    live = set(g['out'])
    for (_,src),ports in zip(reversed(g['nodes']),reversed(spans)):
        require(not live.isdisjoint(ports),'unreachable call')
        live.update(src)
    require(set(range(n))<=live,'unreachable input')


def validate(lib,w=None):
    for i,t in enumerate(lib):
        if 'nodes' in t:
            check(lib,t,i)
            require(t['gen']==1+max((lib[k]['gen'] for k,_ in t['nodes']),default=0),'gen')
            expand(lib,t)
        else:
            require(type(t['n']) is int and t['n']>0 and t['gen']==0,'primitive')
            require(len(t['addr'])==len(t['act'])>0,'port count')
            require(all(a in ACTS for a in t['act']),'activation')
            require(all(type(r) is int and r>=0 and (w is None or r<w.size(0))
                        for r in t['addr']),'address')
            require(w is None or t['n']<w.size(1),'weight width')


def expand(lib,g,budget=65536):
    check(lib,g,len(lib))
    flat = []
    next_id = g['n']

    def emit(t,args,limit):
        nonlocal next_id
        env = list(args)
        for k,src in t['nodes']:
            require(0<=k<limit,'recursive or forward type')
            actual = [env[j] for j in src]
            if 'nodes' in lib[k]:
                env.extend(emit(lib[k],actual,k))
            else:
                flat.append([k,actual])
                env.extend(range(next_id,next_id+width(lib[k])))
                next_id += width(lib[k])
                require(next_id<=budget,'expanded port budget')
        return [env[j] for j in t['out']]
    out = emit(g,range(g['n']),len(lib))
    result = dict(n=g['n'],nodes=flat,out=out)
    check(lib,result,len(lib))
    return result


def levels(lib,flat):
    depth = [0]*flat['n']
    layers = defaultdict(list)
    for k,src in flat['nodes']:
        d = 1+max(depth[i] for i in src)
        for addr,act in zip(lib[k]['addr'],lib[k]['act']):
            layers[d].append((len(depth),addr,act,src))
            depth.append(d)
    return layers


class Layer(nn.Module):
    """Repeated edges accumulate before activation."""
    def __init__(self,specs,dim,size):
        super().__init__()
        self.shape = (len(specs),size,dim)
        index,addr,col,bias,dest,acts = [],[],[],[],[],set()
        codes = torch.zeros(len(specs),size,dtype=torch.uint8)
        for b,nodes in enumerate(specs):
            for j,(_,row,act,src) in enumerate(nodes):
                dst = b*size+j
                bias.append(row)
                dest.append(dst)
                index.extend(dst*dim+i for i in src)
                addr.extend([row]*len(src))
                col.extend(range(len(src)))
                acts.add(act)
                codes[b,j] = ACTS.index(act)
        for name,data in [('index',index),('addr',addr),('col',col),('bias',bias),('dest',dest)]:
            self.register_buffer(name,torch.tensor(data,dtype=torch.long))
        self.acts = sorted(acts)
        self.register_buffer('codes',codes[:,None,:])

    def forward(self,x,w):
        m,h,d = self.shape
        a = w.new_zeros(m*h*d).scatter_add_(0,self.index,w[self.addr,self.col]).view(m,h,d)
        b = w.new_zeros(m*h).scatter_(0,self.dest,w[self.bias,-1]).view(m,1,h)
        z = torch.bmm(x,a.transpose(1,2))
        z = z+b.to(z.dtype)
        out = z
        for act in self.acts:
            if act!='id':
                f = {'relu':torch.relu,'tanh':torch.tanh,'silu':nn.functional.silu}[act]
                out = f(z) if len(self.acts)==1 else torch.where(self.codes==ACTS.index(act),f(z),out)
        return out


class Program(nn.Module):
    def __init__(self,lib,maps):
        super().__init__()
        validate(lib)
        self.m = len(maps)
        self.n = maps[0]['n']
        self.o = len(maps[0]['out'])
        require(all(g['n']==self.n and len(g['out'])==self.o for g in maps),'bucket shape')
        self.layers = nn.ModuleList()
        flat = [expand(lib,g) for g in maps]
        plans = [levels(lib,g) for g in flat]
        remap = [dict(enumerate(range(self.n))) for g in flat]
        dim = self.n
        for depth in range(1,1+max(map(len,plans))):
            size = max(len(p[depth]) for p in plans)
            specs = []
            for p,ids in zip(plans,remap):
                specs.append([(i,a,act,[ids[s] for s in src]) for i,a,act,src in p[depth]])
                ids.update((node[0],dim+j) for j,node in enumerate(p[depth]))
            self.layers.append(Layer(specs,dim,size))
            dim += size
        self.register_buffer('out',torch.tensor([[ids[i] for i in g['out']]
                                                for g,ids in zip(flat,remap)]))

    def scalar(self,x,w):
        h = x.expand(self.m,-1,-1)
        for layer in self.layers:
            z = layer(h,w)
            h = torch.cat((h.to(z.dtype),z),dim=-1)
        return h.gather(-1,self.out[:,None,:].expand(-1,h.size(1),-1))

    def forward(self,x,w):
        require(tuple(x.shape[-3:])==(3,32,32) and self.n==48,'RGB 32x32 required')
        b = x.shape[-4]
        p = x.reshape(-1,b,3,8,4,8,4).permute(0,1,3,5,2,4,6).reshape(-1,b*64,48)
        h = self.scalar(p,w).reshape(self.m,b,2,4,2,4,self.o)
        return h.mean((3,5),dtype=torch.float64 if h.dtype==torch.float64 else torch.float32).flatten(2)


def predict(features,head):
    return features @ head[..., :-1,:] + head[..., -1:,:]

