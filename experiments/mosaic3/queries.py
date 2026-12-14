"""Check individual predictions and exact train/query overlap.

Without --official only the held-out train validation images are used.
"""
import argparse
import base64
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
if __package__:
    from . import data, recount, stats
else:
    import data, recount, stats


def tasks(domain):
    return range(20) if domain=='cifar' else [0]


class Queries:
    def __init__(self, root, official=False):
        self.root = root
        self.official = official
        self.split = 'test' if official else 'val'
        self.records = {}
        self.manifest = {}
        self.overlap = {}
        # Match all IDX inputs against both IDX domains, including the opposite source.
        train = defaultdict(list)
        for domain in data.DOMAINS:
            x,_,_ = data.raw(root,domain)
            ids = np.arange(len(x)) if official else np.concatenate(
                [data.ids_for(root,domain,t) for t in tasks(domain)])
            for i in ids:
                train[hashlib.sha256(x[i].tobytes()).digest()].append((domain,int(i)))
        for domain in data.DOMAINS:
            for task in tasks(domain):
                x,y,ids = data.load(root,domain,task,self.split)
                key = f'{domain}/{task}'
                self.records[key] = y,ids
                self.manifest[key] = data.idhash(ids)
                matches = {}
                for i,pixels in enumerate(x):
                    v = train.get(hashlib.sha256(pixels.tobytes()).digest())
                    if v:
                        matches[int(ids[i])] = v
                self.overlap[key] = matches

    @lru_cache(None)
    def training(self,domain,task,shot,rep):
        return set(data.ids_for(self.root,domain,task,'train',shot,rep))

    def sensitivity(self,r,source_sets):
        """Recount from predictions, including a conservative all-train exclusion.

        source_sets maps a source library id to the source domain and task ids
        that trained it. No source is used for a scratch run.
        """
        stats.validate_row(r)
        if (r['phase']=='test')!=self.official:
            raise ValueError('query phase')
        ds = r['dataset']
        task = max(r['task'],0)
        key = f'{ds}/{task}'
        y,ids = self.records[key]
        check = recount.check
        check(self.manifest[key]==r['query']['ids_hash'],'query id hash')
        raw = base64.b64decode(r['pred_b64'],validate=True)
        check(recount.sha(raw)==r['pred_hash'],'prediction hash')
        pred = np.frombuffer(raw,np.uint8)
        nc = len(r['cm'])
        check(len(pred)==len(y) and pred.max()<nc,'prediction range')
        cm = np.bincount(y*nc+pred,minlength=nc*nc).reshape(nc,nc)
        check(cm.tolist()==r['cm'],'wrong confusion matrix '+r['id'])
        support = self.training(ds,task,r['shot'],r['rep'])
        check(data.idhash(sorted(support))==r['support']['ids_hash'],'support id hash')
        library = r['config'].get('source')
        sources = [] if not library else source_sets[library]
        excluded = []
        for i,pairs in self.overlap[key].items():
            for domain,j in pairs:
                if ((domain==ds and j in support) or
                    any(domain==d and j in self.training(d,max(t,0),None,0) for d,t in sources)):
                    excluded.append(i)
                    break
        mask = np.isin(ids,excluded)
        any_train = np.isin(ids,list(self.overlap[key]))
        hit = pred==y
        return dict(n=len(ids),correct=int(hit.sum()),
                    used_removed=int(mask.sum()),used_correct=int(hit[~mask].sum()),
                    all_removed=int(any_train.sum()),all_correct=int(hit[~any_train].sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    p.add_argument('--official',action='store_true',help='only after test freeze')
    p.add_argument('--manifest',type=Path)
    a = p.parse_args()
    q = Queries(a.root,a.official)
    if a.manifest:
        a.manifest.write_text(json.dumps(q.manifest,sort_keys=True,indent=2)+'\n')
    print(json.dumps(q.overlap,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
