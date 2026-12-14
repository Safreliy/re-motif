import json
import sys
import data

def manifest(root, extended=False):
    data.verify(root)
    out = {}
    for domain in data.DOMAINS:
        for t in (range(20) if domain=='cifar' else [0]):
            def ids(*a):
                return data.ids_for(root,domain,t,*a,pilot=not extended)
            train, val = ids('train'), ids('val')
            assert not set(train).intersection(val)
            shots = [5,20,100] if domain=='cifar' else [10,50,200]
            out[f'{domain}/{t}'] = dict(labels=data.classes(root,domain,t),
                train=data.idhash(train), val=data.idhash(val),
                support={f'{n}/{s}':data.idhash(ids('train',n,s))
                         for n in shots for s in range(5 if extended else 3)})
    return out

if __name__ == '__main__':
    print(json.dumps(manifest(sys.argv[1], '--extended' in sys.argv),sort_keys=True,indent=2))

