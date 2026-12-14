"""Optional wider graph samplers. Same IR, source objectives and hard decoder."""
from collections import defaultdict
import random
import graph


class Builder:
    """Separate address streams from structure. Fixed mode fixes only the latter."""
    def __init__(self,lib,seed,fixed,forced=None):
        self.lib = lib
        self.rng = random.Random(742 if fixed else seed*37+742)
        self.address = random.Random(seed*313+450)
        self.pool = defaultdict(list)
        for i,t in enumerate(lib):
            self.pool[t['n'],graph.width(t),t['gen']].append(i)
        if forced is not None:
            self.pool[4,4,lib[forced]['gen']] = [forced]
        self.nodes = []
        self.next = 48
        self.repeat = {}

    def emit(self,k,args):
        self.nodes.append([k,list(args)])
        size = graph.width(self.lib[k])
        self.next += size
        return list(range(self.next-size,self.next))

    def one(self,args,size=4):
        return self.emit(self.address.choice(self.pool[len(args),size,0]),args)

    def block(self,args,depth,slot):
        # Draw the primitive path even in the grown arm. Substituting a macro
        # must not shift any random draws in the rest of the architecture.
        path = [self.address.choice(self.pool[4,4,0]) for _ in range(depth)]
        key = self.address.getrandbits(32)
        for gen in range(depth-1,0,-1):
            bank = self.pool[4,4,gen]
            if bank:
                k = self.repeat.setdefault((depth,slot),bank[key%len(bank)])
                args = self.emit(k,args)
                path = path[gen+1:]
                break
        for k in path:
            args = self.emit(k,args)
        return args

    def mixed(self,args):
        choice = self.rng.randrange(4)
        if choice==0:
            return self.one(args[:1],2)+self.one(args[1:],2)
        if choice==1:
            return self.one(args,1)+self.one(args,3)
        if choice==2:
            return self.one(args[:2],2)+self.one(args[2:],2)
        return self.one(args)

    def finish(self,out):
        self.rng.shuffle(out)
        assert len(out)==48
        return dict(n=48,nodes=self.nodes,out=out)


def spatial(b):
    rng = b.rng
    channels = rng.sample(range(3),3)
    orientation = rng.sample([0,1,4,5],4)
    groups = []
    for pos in [0,2,8,10]:
        for c in channels:
            args = [16*c+pos+j for j in orientation]
            i = len(groups)
            groups.append(b.block(args,2+i%2,i//2) if i<6 else b.one(args))
    # Preserve at least two live channels of every first-stage call. The
    # remaining ports may skip back to any original input or any early group.
    out = []
    for p in range(4):
        for j in range(3):
            i = 3*p+j
            args = [groups[3*p+c][j] for c in range(3)]
            if rng.random()<.5:
                args.append(groups[i][3])
            else:
                c = rng.randrange(3)
                args.append(16*c+[0,2,8,10][p]+rng.choice(orientation))
            rng.shuffle(args)
            if i<6:
                z = b.block(args,2+i%2,i//2)
                # The last two readout ports may expose earlier computations.
                if rng.random()<.65:
                    z[rng.choice([2,3])] = rng.choice(args)
                out.extend(z)
            else:
                out.extend(b.mixed(args))
    return b.finish(out)


def mesh(b):
    rng = b.rng
    x = rng.sample(range(48),48)
    live = []
    for i in range(12):
        args = x[4*i:4*i+4]
        live.extend(b.block(args,2+i%2,i//2) if i<6 else b.mixed(args))
    # Keep all 48 frontier slots live. Any earlier scalar can feed extra ports.
    # A separate pool per round bounds height while permitting skips and merges.
    history = list(range(48))
    for turn in range(rng.randint(2,4)):
        rng.shuffle(live)
        cursor = 0
        end = []
        history.extend(live)
        for j in range(6):
            if turn==0 and j<2:
                end.extend(b.block(live[cursor:cursor+4],2+j,0))
                cursor += 4
                continue
            n,o = rng.choice([(1,2),(2,2),(3,2),(4,1),(4,3),(4,4)])
            take = min(n,o)
            args = live[cursor:cursor+take]
            cursor += take
            args += [rng.choice(history) for _ in range(n-take)]
            rng.shuffle(args)
            produced = b.one(args,o)
            end.extend(rng.sample(produced,take))
        live = live[cursor:]+end
    return b.finish(live)


def make_map(lib,seed,mode,forced=None,source=False):
    name = mode.removesuffix('_fixed')
    if name=='dag':
        fixed = mode.endswith('_fixed')
        return dag(Builder(lib,seed,fixed,forced),0 if fixed else seed,source)
    fn = {'spatial':spatial,'mesh':mesh}[name]
    return fn(Builder(lib,seed,mode.endswith('_fixed'),forced))



# (input ports, output ports, serial depth, conservative primitive count).
# Mutations can introduce two parallel depth-2 branches in a depth-3 type.
_SHAPES = [(1,2,1,1),(2,2,1,1),(3,2,1,1),(4,1,1,1),(4,3,1,1),
           (4,4,1,1),(4,4,1,1),(4,4,2,3),(4,4,3,7)]


def dag_plan(seed,require_slot=False):
    """Generate a wiring before choosing any type IDs, so both arms share it.

    A pending tuple means at least one of its ports must be consumed, or read
    out directly. Extra ports can use ANY earlier value, with replacement.
    No groups, predetermined parents, spatial mask or adjacent-layer mask.
    """
    rng = random.Random(seed*37+742)
    for attempt in range(128):
        pending = [(i,) for i in range(48)]
        levels = [0]*48
        budget = rng.randrange(34,49)
        plan = []
        while budget:
            n,o,d,cost = rng.choice(_SHAPES)
            if cost>budget:
                d,cost = 1,1
            # Favor unsatisfied ports but retain positive probability of any
            # source for each input. A sample exceeding depth is retried.
            chosen = []
            left = pending.copy()
            for _ in range(n):
                if left and rng.random()<.75:
                    j = rng.choice(rng.choice(left))
                else:
                    j = rng.randrange(len(levels))
                chosen.append(j)
                for ix,ports in enumerate(left):
                    if j in ports:
                        left.pop(ix)
                        break
            height = max(levels[j] for j in chosen)+d
            if height>12:
                break
            budget -= cost
            start = len(levels)
            levels.extend([height]*o)
            # The last output of a composite may bypass its final node.
            left.append(tuple(range(start,start+o-int(d>1))))
            pending = left
            plan.append((o,d,chosen))
        if len(pending)>48 or not plan or (require_slot and not any(d==3 for _,d,_ in plan)):
            continue
        out = [rng.choice(ports) for ports in pending]
        out.extend(rng.randrange(len(levels)) for _ in range(48-len(out)))
        rng.shuffle(out)
        return plan,out
    raise ValueError('could not satisfy source placement budget')


def dag(b,seed,require_slot):
    plan,out = dag_plan(seed,require_slot)
    exposed = list(range(48))
    for slot,(o,d,src) in enumerate(plan):
        args = [exposed[j] for j in src]
        exposed.extend(b.one(args,o) if d==1 else b.block(args,d,slot))
    g = dict(n=48,nodes=b.nodes,out=[exposed[j] for j in out])
    # Each primitive has at most 4*4 MAC, so 48 calls imply <=768 MAC.
    return g

