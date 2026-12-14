"""Source library and sampling prior for hard graph search."""
import random
import torch
import graph


def base(seed):
    gen = torch.Generator().manual_seed(seed)
    lib,rows = [],[]
    for n,o,count in [(4,4,32),(2,2,16),(1,2,4),(3,2,4),(4,1,4),(4,3,4)]:
        for _ in range(count):
            lib.append(dict(n=n,addr=list(range(len(rows),len(rows)+o)),act=['relu']*o,gen=0))
            a = torch.zeros(o,5)
            a[:,:n] = torch.nn.functional.normalize(torch.randn(o,n,generator=gen),dim=1)*2**.5
            rows.extend(a)
    return lib,torch.stack(rows)


def make_map(lib,seed,mode='free'):
    if mode.removesuffix('_fixed') in ('spatial','mesh','dag'):
        from graph_modes import make_map as enhanced
        return enhanced(lib,seed,mode)
    if mode not in ('free','fixed','iii'):
        raise ValueError(mode)
    rng = random.Random(seed)
    wires = random.Random(seed+131 if mode!='fixed' else 0)
    pool = {}
    for k,t in enumerate(lib):
        pool.setdefault((t['n'],graph.width(t),t['gen']),[]).append(k)
    nodes = []
    cursor = 48

    def call(n,o,args,gen=0):
        nonlocal cursor
        k = rng.choice(pool[n,o,gen])
        nodes.append([k,args])
        cursor += o
        return list(range(cursor-o,cursor))

    prev = list(range(48))
    if mode=='iii':
        for _ in range(4):
            nxt = []
            odd = list(range(1,48,2))
            for i in rng.sample(range(24),24):
                j = (i+1)%24
                if rng.random()<.5 and all((odd[b]-2*a)%48 in (45,47,1,3)
                                            for a,b in [(i,j),(j,i)]):
                    odd[i],odd[j] = odd[j],odd[i]
            for i,j in enumerate(odd):
                nxt.extend(call(2,2,[prev[2*i],prev[j]]))
            prev = nxt
        return dict(n=48,nodes=nodes,out=prev)
    # One bank of two/three-call paths, then cross-path wiring with skips.
    # Substitute entire paths by compatible learned components when available.
    wires.shuffle(prev)
    mid = []
    for i in range(12):
        rng = random.Random(seed*31+i)
        args = prev[4*i:4*i+4]
        depth = 2+i%2
        if (4,4,depth-1) in pool and i%4<2:
            args = call(4,4,args,depth-1)
        elif depth==3 and (4,4,1) in pool and i%4==1:
            args = call(4,4,call(4,4,args,1))
        else:
            for _ in range(depth):
                args = call(4,4,args)
        mid.extend(args)
    # Each bank keeps two live ports. Additional edges can fan out or skip.
    rng = random.Random(seed*31+12)
    core = [mid[i] for i in range(48) if i%4<2]
    extra = [mid[i] for i in range(48) if i%4>=2]
    for i in range(0,24,3):
        extra[i] = wires.choice(prev+mid)
    wires.shuffle(core)
    wires.shuffle(extra)
    out = []
    for i in range(0,24,2):
        args = core[i:i+2]+extra[i:i+2]
        wires.shuffle(args)
        if i%8==0:
            out += call(1,2,args[:1])+call(3,2,args[1:])
        elif i%8==2:
            out += call(4,1,args)+call(4,3,args)
        elif i%8==4:
            out += call(2,2,args[:2])+call(2,2,args[2:])
        else:
            out += call(4,4,args)
    return dict(n=48,nodes=nodes,out=out)



def extract(lib,maps,generation):
    """Mine consecutive closed subgraphs. The external interface is four ports."""
    found = []
    for task,g in enumerate(maps):
        cursor = g['n']
        for pos,((k,_),(j,src)) in enumerate(zip(g['nodes'],g['nodes'][1:])):
            if (lib[k]['gen']==generation-1 and lib[j]['gen']==0
                    and lib[k]['n']==graph.width(lib[k])==lib[j]['n']==graph.width(lib[j])==4
                    and src==list(range(cursor,cursor+4))):
                found.append((task,pos,k,j))
            cursor += graph.width(lib[k])
    return found


def connected(lib,maps,generation):
    """Include partially connected and non-adjacent pairs in the general prior."""
    found = []
    for task,g in enumerate(maps):
        starts = {}
        cursor = g['n']
        for pos,(k,src) in enumerate(g['nodes']):
            if lib[k]['n']==graph.width(lib[k])==4:
                if not lib[k]['gen']:
                    for start,(first,parent) in starts.items():
                        internal = [v-start+4 if start<=v<start+4 else None for v in src]
                        if any(v is not None for v in internal):
                            # Preserve the observed parent-child edges and
                            # complete missing or duplicate inputs by mutation.
                            left = [4,5,6,7]
                            for j,v in enumerate(internal):
                                if v in left:
                                    left.remove(v)
                                else:
                                    internal[j] = None
                            mid = [v if v is not None else left.pop(0) for v in internal]
                            found.append((task,first,parent,k,pos,mid,src))
                if lib[k]['gen']==generation-1:
                    starts[cursor] = (pos,k)
            cursor += graph.width(lib[k])
    return found


def propose(lib,maps,generation,seed,count,general=False):
    rng = random.Random(seed)
    pool = (connected if general else extract)(lib,maps,generation)
    if not pool:
        raise ValueError('no closed paths to mine')
    rng.shuffle(pool)
    variants = ['extract','rewire','fork_merge','duplicate','delete_edge','redirect','swap_output']
    result = []
    for i in range(count):
        task,pos,k,j,*link = pool[i%len(pool)]
        op = variants[i%len(variants)]
        args = [0,1,2,3]
        mid = link[1].copy() if link else [4,5,6,7]
        nodes = [[k,args]]
        if op=='rewire':
            rng.shuffle(mid)
            mid[rng.randrange(4)] = rng.randrange(4)
        elif op in ('fork_merge','duplicate'):
            other = k if op=='duplicate' else rng.randrange(32)
            nodes.append([other,rng.sample(args,4)])
            mid = rng.sample(mid,2)+rng.sample([8,9,10,11],2)
        elif op=='delete_edge':
            mid.pop(rng.randrange(4))
            # Merge two ports into one input by aliasing the surviving source.
            mid.append(rng.choice(mid))
        elif op=='redirect':
            j = rng.randrange(32)
        nodes.append([j,mid])
        out = list(range(4*len(nodes),4*len(nodes)+4))
        if op=='swap_output':
            rng.shuffle(out)
            out[-1] = rng.choice(mid)
        t = dict(n=4,nodes=nodes,out=out,gen=generation)
        graph.check(lib,t,len(lib))
        result.append(dict(type=t,op=op,source_task=task,source_pos=pos))
        if link:
            result[-1].update(child_pos=link[0],completed_ports=link[1],observed_ports=link[2])
    return result


def randomize(lib,w,seed):
    """Randomize primitive orientations and macro parent identities, preserving norms/degrees."""
    import copy
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    random_w = torch.randn(w.shape,generator=gen).to(w.device)
    changed = copy.deepcopy(lib)
    for i,t in enumerate(changed):
        if 'nodes' in t:
            for node in t['nodes']:
                old = lib[node[0]]
                choices = [j for j,b in enumerate(lib[:i]) if b['n']==old['n']
                           and graph.width(b)==graph.width(old) and b['gen']==old['gen']
                           and len(b.get('nodes',[]))==len(old.get('nodes',[]))]
                node[0] = rng.choice(choices)
                rng.shuffle(node[1])
        else:
            random_w[t['addr'],t['n']:-1] = 0
    random_w[:,-1] = w[:,-1]
    random_w[:,:-1] = torch.nn.functional.normalize(random_w[:,:-1],dim=1)*w[:,:-1].norm(dim=1,keepdim=True)
    graph.validate(changed,random_w)
    return changed,random_w



def replace(lib,g,generation,new_id):
    """Contract compatible closed paths, retargeting every downstream consumer."""
    ids = dict(enumerate(range(g['n'])))
    cursor = out = g['n']
    p = 0
    nodes = []
    for i in range(12):
        count = 2+i%2
        # Generation 1 paths already contracted in the incumbent.
        if lib[g['nodes'][p][0]]['gen']==1:
            count -= 1
        if i%4==generation-1 or (generation==1 and i%4==1):
            k,src = g['nodes'][p]
            if count<2 or lib[k]['gen']!=generation-1 or g['nodes'][p+1][1]!=list(range(cursor,cursor+4)):
                raise ValueError('incompatible extraction scaffold')
            nodes.append([new_id,[ids[j] for j in src]])
            ids.update((cursor+4+j,out+j) for j in range(4))
            cursor += 8
            out += 4
            p += 2
            if count==3:
                k,src = g["nodes"][p]
                nodes.append([k,[ids[j] for j in src]])
                ids.update((cursor+j,out+j) for j in range(4))
                cursor += 4
                out += 4
                p += 1
        else:
            for _ in range(count):
                k,src = g['nodes'][p]
                nodes.append([k,[ids[j] for j in src]])
                ids.update((cursor+j,out+j) for j in range(4))
                cursor += 4
                out += 4
                p += 1
    for k,src in g['nodes'][p:]:
        nodes.append([k,[ids[j] for j in src]])
        size = graph.width(lib[k])
        ids.update((cursor+j,out+j) for j in range(size))
        cursor += size
        out += size
    return dict(n=g['n'],nodes=nodes,out=[ids[i] for i in g['out']])
