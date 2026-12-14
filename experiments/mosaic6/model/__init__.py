"""Mosaic VI. Compile addresses, never collapse intermediate feature maps."""
import copy
import random
import torch
from torch import nn
import torch.nn.functional as F

BASE = 16


def build(config, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        if config.get('inner')=='untied':
            from .untied import Untied
            return Untied(seed,**config)
        return Mosaic(seed, **config)


def restore(payload):
    m = build(payload['config'], payload['seed'])
    m.defs = copy.deepcopy(payload['defs'])
    for name, record in payload['tasks'].items():
        m.add_task(name, record['classes'], record['seed'])
        m._set(name, record['map'])
    m.versions = copy.deepcopy(payload.get('versions',{}))
    m.load_state_dict(payload['state'])
    return m


class Mosaic(nn.Module):
    from .retention import seal, recall, bootstrap_bn

    def __init__(self, seed, width=64, levels=6, group=4, inner="silu",
                 gain=1., limit=64, skip=1., pool=2):
        super().__init__()
        self.config = dict(width=width, levels=levels, group=group, inner=inner,
                           gain=gain, limit=limit, skip=skip, pool=pool)
        assert width % group == 0 and levels >= 2 and limit >= 48
        self.width, self.levels, self.group = width, levels, group
        self.seed, self.inner, self.gain = seed, inner, gain
        self.limit, self.skip, self.pool = limit, skip, pool
        self.patch = nn.Sequential(nn.Conv2d(3, width, 2, 2, bias=False),
                                   nn.BatchNorm2d(width), nn.SiLU())
        self.bank = nn.Parameter(torch.randn(BASE, group, group, 3, 3)/(9*group)**.5)
        self.mix = nn.ModuleList(nn.Sequential(nn.Conv2d(width, width, 1, bias=False),
                                               nn.BatchNorm2d(width)) for _ in range(levels))
        self.heads = nn.ModuleDict()
        self.tasks = {}
        self.versions = {}
        self.defs = [dict(kind='kernel', born='source') for _ in range(BASE)]
        for i in range(BASE):
            self.defs.append(dict(kind='P', left=i, right=(i+5)%BASE, born='source'))
        for i in range(BASE):
            self.defs.append(dict(kind='Q', left=i+BASE, right=(3*i+1)%BASE, born='source'))
        ids = list(range(32,48)) * ((width//group*levels+15)//16)
        random.Random(seed).shuffle(ids)
        self.initial = ids[:width//group*levels]
        self.intervene = {}
        self.trace = None
        self._pending = None

    def add_task(self, task_id, nclasses, seed):
        name = str(task_id)
        if name in self.tasks or len(self.tasks) >= 24 or self._pending is not None:
            raise ValueError(name)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            h = nn.Linear(self.width*self.pool**2, nclasses)
        self.heads[name] = h.to(self.bank)
        routes = self.tasks[next(reversed(self.tasks))]['map'] if self.tasks else self.initial
        self.tasks[name] = dict(classes=nclasses, seed=seed)
        self.register_buffer('_ids_'+name, None, persistent=False)
        self._set(name, routes)
        return self

    def _set(self, name, routes):
        self.tasks[name]['map'] = list(routes)
        paths = []
        for q in routes:
            p, c = self.defs[q]['left'], self.defs[q]['right']
            a, b = self.defs[p]['left'], self.defs[p]['right']
            paths.append([a,b,c,p,q])
        ids = torch.tensor(paths, device=self.bank.device).view(self.levels,-1,5)
        setattr(self, '_ids_'+name, ids.transpose(1,2).contiguous())

    def head(self, task_id):
        return self.heads[str(task_id)]

    def _phi(self, x, kind='P'):
        if self.inner in ('silu_p','silu_q'):
            if self.inner[-1] != kind.lower():
                return x
            return F.silu(x) if self.gain == 1 else F.silu(x*self.gain)/self.gain
        if self.inner == 'identity':
            return x
        if self.inner == 'silu':
            return F.silu(x) if self.gain == 1 else F.silu(x*self.gain)/self.gain
        if self.inner == 'relu':
            return F.relu(x)
        if self.inner == 'gate':
            return x*(2*torch.sigmoid(x*self.gain))
        raise ValueError(self.inner)

    def _merge(self, x, y):
        return (x*self.skip + y) * (1+self.skip**2)**-.5

    def _resolve(self,t):
        """One substitution per node, so a permutation cannot cycle."""
        op = self.intervene.get(t)
        if isinstance(op,int):
            if not 0<=op<len(self.defs) or self.defs[op]['kind'] != self.defs[t]['kind']:
                raise ValueError("permutation must preserve generation")
            return op,None
        if op=='ancestor' and 'parent' in self.defs[t]:
            return self.defs[t]['parent'],None
        if op not in (None,'zero','identity','ancestor','noop'):
            raise ValueError(op)
        return t,op

    def _edited(self,task_id):
        # Fast path retains full groups. A change in depth uses the interpreter.
        rows = []
        for root in self.tasks[str(task_id)]['map']:
            q,oq = self._resolve(root)
            p,op = self._resolve(self.defs[q]['left'])
            c,oc = self._resolve(self.defs[q]['right'])
            a,oa = self._resolve(self.defs[p]['left'])
            b,ob = self._resolve(self.defs[p]['right'])
            if 'ancestor' in (oa,ob,oc,op,oq):
                return None
            rows.append([a,b,c,p,q,oa=='zero',ob=='zero',oc=='zero',op=='zero',oq=='zero',
                         op=='identity',oq=='identity'])
        matrix = torch.tensor(rows,dtype=torch.long,device=self.bank.device)
        matrix = matrix.reshape(self.levels,-1,12).transpose(1,2)
        flags = matrix[:,5:].bool().repeat_interleave(self.group,dim=2)
        return matrix[:,:5], flags[...,None,None]

    def features(self, x, task_id):
        x = self.patch(x)
        ids = getattr(self, '_ids_'+str(task_id))
        slow = -1 in self.intervene
        flags = None
        if self.intervene and not slow:
            edit = self._edited(task_id)
            if edit is None:
                slow = True
            else:
                ids,flags = edit
        weights = self.bank.index_select(0, ids[:,:3].reshape(-1)).reshape(
            self.levels, 3, self.width, self.group, 3, 3)
        groups = self.width//self.group
        for l, layer in enumerate(self.mix):
            if l == min(2, self.levels-1):
                x = F.avg_pool2d(x, 2)
            if slow:
                q = torch.cat([self.component(t, z) for t,z in zip(
                    self.tasks[str(task_id)]['map'][l*groups:(l+1)*groups],
                    x.split(self.group,1))],1)
            else:
                u,v,w = weights[l].unbind()
                a = F.conv2d(x,u,padding=1,groups=groups)
                if flags is None:
                    p = self._merge(x,F.conv2d(self._phi(a),v,padding=1,groups=groups))
                    q = self._merge(x,F.conv2d(self._phi(p,'Q'),w,padding=1,groups=groups))
                else:
                    za,zb,zc,zp,zq,ip,iq = flags[l].unbind()
                    a = a.masked_fill(za,0.)
                    b = F.conv2d(torch.where(ip,a,self._phi(a)),v,padding=1,groups=groups)
                    p = self._merge(x,b.masked_fill(zb,0.)).masked_fill(zp,0.)
                    c = F.conv2d(torch.where(iq,p,self._phi(p,'Q')),w,padding=1,groups=groups)
                    q = self._merge(x,c.masked_fill(zc,0.)).masked_fill(zq,0.)
                if self.trace is not None:
                    self.trace(dict(level=l,x=x,a=a,p=p,q=q,ids=ids[l,[0,3,4]]))
            x = F.silu(x + layer(q))
        return F.avg_pool2d(x,x.shape[-1]//self.pool).flatten(1)

    def forward(self,x,task_id):
        return self.head(task_id)(self.features(x,task_id))

    def component(self,type_id,x):
        t,op = self._resolve(int(type_id))
        spec = self.defs[t]
        if op == 'zero':
            return x*0
        if op == 'ancestor':
            return self.component(spec.get('parent',spec.get('left',t)),x) if t>=BASE else x
        if t < BASE:
            return F.conv2d(x,self.bank[t],padding=1)
        z = self.component(spec['left'],x)
        return self._merge(x,self.component(spec['right'],z if op=='identity' else self._phi(z,spec['kind'])))

    def export(self):
        if self._pending is not None:
            raise RuntimeError("commit or reject pending proposal first")
        return dict(config=self.config.copy(), seed=self.seed, tasks=copy.deepcopy(self.tasks),
                    defs=copy.deepcopy(self.defs), versions=copy.deepcopy(self.versions),
                    state={k:v.detach().to('cpu',copy=True) for k,v in self.state_dict().items()})

    def dependencies(self):
        return {i:[d['left'],d['right']] if i>=BASE else [] for i,d in enumerate(self.defs)}

    def masks(self):
        return {k:getattr(self,'_ids_'+k) for k in self.tasks}

    def proposals(self, task_id, count, seed, growth=True, placement="all", rollback=False):
        """One site family per edit. Same site RNG irrespective of growth."""
        name = str(task_id)
        if self._pending is not None or name != next(reversed(self.tasks)):
            raise ValueError("Start a search only at the current frontier")
        if growth and len(self.defs) >= self.limit:
            raise ValueError("full library")
        routes = self.tasks[name]['map']
        site_rng = random.Random(seed)
        donor_rng = random.Random(seed ^ 403)
        parents = sorted(set(routes))
        existing = {(d['left'],d['right']) for d in self.defs if d['kind']=='Q'}
        out, used = [], set()
        revert = None
        if rollback and growth and count and max(parents)>=48:
            newest = max(parents)
            seed_root = newest
            while seed_root>=48:
                seed_root = self.defs[seed_root]['parent']
            revert = dict(parent=newest, target=seed_root, definition=None, rollback=True,
                          positions=[k for k,t in enumerate(routes) if t==newest])
        for j in range(count-int(revert is not None)):
            if j % len(parents) == 0:
                site_rng.shuffle(parents)
            parent = parents[j % len(parents)]
            positions = [k for k,t in enumerate(routes) if t == parent]
            if placement == 'late2':
                positions = positions[-2:]
            elif placement == 'random2':
                positions = sorted(random.Random(seed*29+j).sample(positions,min(2,len(positions))))
            elif placement != 'all':
                raise ValueError(placement)
            spec = self.defs[parent]
            if growth:
                # Reuse a complete inner program or change the final kernel.
                choices = [(p,c) for p in range(BASE,2*BASE) for c in range(BASE)
                           if (p,c) not in existing and
                           (p==spec['left'] or c==spec['right'])]
            else:
                choices = [i for i in range(32,len(self.defs)) if i!=parent]
            choices = [a for a in choices if (parent,a) not in used]
            if not choices:
                raise ValueError("requested more unique edits than available")
            donor = donor_rng.choice(choices)
            used.add((parent,donor))
            new = (dict(kind='Q', left=donor[0], right=donor[1], parent=parent, born=name)
                   if growth else None)
            out.append(dict(parent=parent, positions=positions, definition=new,
                            target=len(self.defs) if growth else donor))
            if placement!='all':
                out[-1]['placement'] = placement
        if revert is not None:
            out.append(revert)
        return out

    def apply_proposal(self, task_id, p):
        name = str(task_id)
        if self._pending is not None:
            owner, base, n = self._pending
            assert owner == name
            del self.defs[n:]
            self._pending = None
        else:
            base, n = self.tasks[name]['map'], len(self.defs)
        routes = base.copy()
        if p is not None:
            self._pending = (name,base,n)
            if p['definition'] is not None:
                assert p['target'] == n and n < self.limit
                self.defs.append(p['definition'].copy())
            for k in p['positions']:
                assert base[k] == p['parent']
                routes[k] = p['target']
        self._set(name,routes)
        return self

    def commit_proposal(self, task_id, p):
        self.apply_proposal(task_id,p)
        self._pending = None
        return self

    @torch.no_grad()
    def anchor(self):
        """Call on device before task updates. Temporary, one shared state only."""
        self._anchor = [(x,x.clone()) for k,x in self.state_dict(keep_vars=True).items()
                        if not k.startswith('heads.') and x.is_floating_point()]
        return self

    @torch.no_grad()
    def protect(self, strength):
        """Post-step proximal update. Includes BN running moments."""
        if not 0 <= strength <= 1:
            raise ValueError(strength)
        if strength:
            torch._foreach_lerp_(*zip(*self._anchor), float(strength))
