"""Independent split audit by raw pixel SHA-256. Omit --official until frozen."""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json

import numpy as np
import data


def inspect(root, domain, official=False):
    buckets = defaultdict(list)
    result = {}
    train, val = set(), set()
    supports = defaultdict(list)
    tasks = range(20) if domain == 'cifar' else [0]
    for test in ([False, True] if official else [False]):
        x,y,c = data.raw(root,domain,test)
        assert len(x) == len(c) == len(y)
        assert y.min() == 0 and y.max() == (99 if domain == 'cifar' else 9)
        for i, sample in enumerate(x):
            buckets[hashlib.sha256(sample.tobytes()).digest()].append((test,i,int(c[i]),int(y[i])))
        covered = set()
        for t in tasks:
            labels = data.classes(root,domain,t)
            all_ids = set(np.flatnonzero(c == t))
            assert not covered.intersection(all_ids)
            covered.update(all_ids)
            assert set(y[list(all_ids)]) == set(labels)
            if domain == 'cifar':
                assert Counter(y[list(all_ids)]) == {k:100 if test else 500 for k in labels}
            if test:
                assert set(data.ids_for(root,domain,t,'test')) == all_ids
                continue
            def ids(*args):
                return set(data.ids_for(root,domain,t,*args))
            a,b = ids('train'),ids('val')
            assert not a & b and a | b == all_ids
            train.update(a)
            val.update(b)
            for seed in range(5):
                prev = set()
                for k in ([5,20,100] if domain=='cifar' else [10,50,200]):
                    z = ids('train',k,seed)
                    assert prev < z < a and len(z)==k*len(labels)
                    assert Counter(y[list(z)]) == dict.fromkeys(labels,k)
                    if domain=='cifar':
                        assert z.isdisjoint(data.VAL_COLLISIONS)
                        supports[t//4,k,seed].extend(z)
                    prev = z
        assert covered == set(range(len(y)))
    dup = [b for b in buckets.values() if len(b)>1]
    if domain=='cifar':
        collisions = {i for b in dup if any(not r[0] and r[1] in val for r in b)
                      for test,i,t,label in b if not test and i in train}
        assert collisions == set(data.VAL_COLLISIONS)
        assert all(len({t//4 for test,i,t,label in b if not test})<=1 for b in dup)
        original = {i:bucket for bucket,b in enumerate(buckets.values()) for test,i,t,label in b if not test}
        result['support_by_four_task_block'] = {}
        for block in range(5):
            for shot in [5,20,100]:
                lists = [supports[block,shot,s] for s in range(5)]
                assert all(len(z)==20*shot for z in lists)
                copies = [len(z)-len({original[i] for i in z}) for z in lists]
                result['support_by_four_task_block'][f'{4*block}-{4*block+3}/{shot}'] = dict(
                    unique_ids=len(set().union(*lists)),selections=100*shot,within_rep_copies=copies)
        result['support_excluded_ids'] = sorted(collisions)
    def partition(row):
        test,i,t,_ = row
        domain_role = 'source' if t<12 else 'valtask' if t<16 else 'target'
        return (domain_role+'/' if domain=='cifar' else '') + ('test' if test else 'fit' if i in train else 'val')
    pairs = Counter(' & '.join(sorted((partition(r),partition(s))))
                    for b in dup for r,s in itertools.combinations(b,2))
    result.update(fit=len(train), val=len(val), duplicate_groups=len(dup),
                  extra_copies=sum(len(b)-1 for b in dup),
                  conflicting_labels=sum(len({r[3] for r in b})>1 for b in dup),
                  pairs=dict(pairs))
    if official:
        result['test_matching_train'] = sorted(i for b in dup if any(not r[0] for r in b)
                                                for test,i,_,_ in b if test)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    p.add_argument('--official',action='store_true')
    args = p.parse_args()
    data.verify(args.root)
    print(json.dumps({name:inspect(args.root,name,args.official) for name in data.DOMAINS},
                     indent=2,sort_keys=True))
