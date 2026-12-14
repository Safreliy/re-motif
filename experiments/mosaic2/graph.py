"""Compile scalar placements to batched linear maps. Each edge has its own ID."""
import math
import torch
from torch import nn


def spread(w,p,num):
    """Distribute num p-port intervals symmetrically over the full row."""
    return [round(i*(w-p)/(num-1)) for i in range(num)]


def layout(name, w, depth, seed):
    import random
    rng = random.Random(seed)
    if w%2 or w<8:
        raise ValueError('use even W>=8')
    if name in ('deep','stages') and depth%2:
        raise ValueError('paired stages need even depth')
    for t in range(depth):
        if name in ('deep','stages'):
            n = w-1
            if t%2 == 0:
                yield 2*n, [([i,i+1],[2*i,2*i+1],None,'in') for i in range(n)]
            else:
                yield w, [([2*i,2*i+1],[i,i+1],(t//2*n+i if name=='deep' else None),'out')
                          for i in range(n)]
            continue
        if name in ('A','C'):
            pairs = [[i,(i+1)%w] for i in range(t%2 if name=='A' else 0,w,2)]
            yield w, [(a,b,None,'22') for b in pairs for a in (pairs if name=='C' else [b])]
            continue
        if name in ('tri','rect','fork'):
            p,q = dict(tri=(3,3),rect=(2,3),fork=(1,2))[name]
            if t%2:
                p,q = q,p
            count = round(4*(w-1)/(p*q))
            yield w, [(list(range(i,i+p)),list(range(j,j+q)),None,f'{p}{q}')
                      for i,j in zip(spread(w,p,count),spread(w,q,count))]
            continue
        if name=='mix':
            # Compress every fourth pair of neighbouring B placements to a 3x3.
            blocks = []
            i = 0
            while i<w-1:
                p = 3 if i%4==t%4 and i+2<w else 2
                a = list(range(i,i+p))
                blocks.append((a,a,None,f'{p}{p}'))
                i += p-1
            yield w,blocks
            continue
        if name not in ('B','dilate','bridge','perm','skip'):
            raise ValueError(name)
        d = (1,2,4,8)[t%4] if name=='dilate' else 1
        if d>=w:
            d = 1
        pairs = [[i,(i+d)%w] for i in range(w-1)]
        sources = list(pairs)
        if name=='bridge':
            # Exchange complete pairs. Each vertex keeps its exact degree.
            for i in rng.sample(range(w//2-1),max(1,w//16)):
                j = i+w//2
                sources[i],sources[j] = sources[j],sources[i]
        if name=='perm':
            rng.shuffle(sources)
        yield w, [(a,b,None,'22') for a,b in zip(sources,pairs)]


class Graph(nn.Module):
    def __init__(self, geometry, width, depth, address='tile', layout_seed=0):
        super().__init__()
        if width < 4 or depth < 1 or address not in ('tile','row','edge'):
            raise ValueError('invalid dimensions or address')
        if geometry=='deep' and address!='tile':
            raise ValueError('deep shares one index across both stages')
        self.geometry, self.width, self.depth = geometry, width, depth
        self.layers, self.slots, self.coefficients, self.forms = [], [], [], {}
        self.S = self.P = 0
        self.fans = []
        n = width
        offsets = []
        for t, (m, blocks) in enumerate(layout(geometry,width,depth,layout_seed)):
            edges, count = [], [0]*m
            for a,b,reuse,key in blocks:
                p,q = len(a),len(b)
                if key not in self.forms:
                    self.forms[key] = len(self.fans)
                    self.fans.extend([p]*(p*q))
                start = self.forms[key]
                if reuse is None:
                    pid, slot = self.P,self.S
                    self.P += 1
                    self.S += dict(tile=1,row=q,edge=p*q)[address]
                    offsets.append(slot)
                else:
                    pid,slot = reuse,offsets[reuse]
                for j,dst in enumerate(b):
                    count[dst] += 1
                    for i,src in enumerate(a):
                        edges.append([src,dst,len(self.slots),pid])
                        self.slots.append(slot+dict(tile=0,row=j,edge=j*p+i)[address])
                        self.coefficients.append(start+j*p+i)
            skip = geometry == 'skip' and t>0
            scale = [1/math.sqrt(c+int(skip)) for c in count]
            self.layers.append(dict(width_in=n,width_out=m,scale=scale,edges=edges,skip=skip))
            n = m
        self.E,self.D = len(self.slots),len(self.fans)
        self.register_buffer('slot', torch.tensor(self.slots))
        self.register_buffer('coord', torch.tensor(self.coefficients))
        self.sizes = [len(l['edges']) for l in self.layers]
        for t,l in enumerate(self.layers):
            self.register_buffer(f'idx{t}',torch.tensor([d*l['width_in']+s for s,d,_,_ in l['edges']]))
            self.register_buffer(f'scale{t}',torch.tensor(l['scale'],dtype=torch.float64))

    def spec(self):
        return dict(width=self.width,depth=self.depth,layers=self.layers,
                    slots=self.slots,coefficients=self.coefficients,forms=self.forms)

    def trace(self,x,decoded):
        if x.ndim != 3 or x.size(-1)!=self.width or decoded.shape!=(len(x),self.E):
            raise ValueError('expected [T,N,W] and [T,E]')
        states = [x]
        for t,(l,b) in enumerate(zip(self.layers,decoded.split(self.sizes,1))):
            n,m = l['width_in'],l['width_out']
            idx = getattr(self,f'idx{t}').expand_as(b)
            matrix = b.new_zeros((len(x),n*m)).scatter_add_(1,idx,b)
            y = x.bmm(matrix.view(-1,m,n).transpose(1,2))
            if l['skip']:
                y = y+states[-2]
            x = (y*getattr(self,f'scale{t}').to(y.dtype)).tanh()
            states.append(x)
        return states[1:]

    def forward(self,x,decoded):
        return self.trace(x,decoded)[-1]

    def metrics(self):
        """Shortest directed distances [output][input]; None means unreachable."""
        w = self.width
        dist = [[0 if i==j else None for i in range(w)] for j in range(w)]
        prev = None
        coverage = []
        for l in self.layers:
            paths = [[] for _ in range(l['width_out'])]
            for src,dst,_,_ in l['edges']:
                paths[dst].append(dist[src])
            if l['skip']:
                for j,row in enumerate(prev):
                    paths[j].append(row)
            prev = dist
            dist = [[min((d+1 for d in col if d is not None),default=None)
                     for col in zip(*rows)] for rows in paths]
            coverage.append([sum(d is not None for d in row) for row in dist])
        return dict(shortest=dist,coverage=coverage,reach=sum(coverage[-1])/w**2)
