"""Mosaic III. Zero-based original file positions separately in train/test."""
import gzip
import hashlib
import tarfile
import struct
from functools import lru_cache
from pathlib import Path
import numpy as np

CHECKS = """
58a81ae192c23a4be8b1804d68e518ed807d710a4eb253b1f2a199162a40d8ec  cifar-100-binary.tar.gz
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609  mnist/train-images-idx3-ubyte.gz
3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c  mnist/train-labels-idx1-ubyte.gz
8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6  mnist/t10k-images-idx3-ubyte.gz
f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6  mnist/t10k-labels-idx1-ubyte.gz
3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84  fashion/train-images-idx3-ubyte.gz
a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845  fashion/train-labels-idx1-ubyte.gz
346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073  fashion/t10k-images-idx3-ubyte.gz
67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5  fashion/t10k-labels-idx1-ubyte.gz
""".strip()
DIGEST = {name:h for h,name in (line.split() for line in CHECKS.splitlines())}
DOMAINS = ('mnist','fashion','cifar')
# Official train IDs duplicating any holdout image. Keep the original
# permutation before filtering so unaffected supports do not change.
VAL_COLLISIONS = (31128, 46851, 8393, 18461, 31828)
SOURCE, VALID, TARGET = range(12), range(12,16), range(16,20)

@lru_cache(None)
def checked(root, name):
    path = Path(root) / name
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20), b''):
            h.update(chunk)
    if h.hexdigest() != DIGEST[name]:
        raise ValueError(f'corrupt file {path}')
    return path

def verify(root):
    for name in DIGEST:
        checked(root,name)
    return True

@lru_cache(None)
def raw(root, dataset, test=False):
    if dataset == 'cifar':
        with tarfile.open(checked(root,'cifar-100-binary.tar.gz'),'r|gz') as tar:
            for member in tar:
                if member.name == 'cifar-100-binary/'+('test' if test else 'train')+'.bin':
                    arr = np.frombuffer(tar.extractfile(member).read(),np.uint8)
                    arr = arr.reshape(10000 if test else 50000,3074)
                    return arr[:,2:].reshape(-1,3,32,32), arr[:,1], arr[:,0]
        raise ValueError('missing CIFAR member')
    if dataset not in DOMAINS:
        raise ValueError(dataset)
    n = 10000 if test else 60000
    def idx(file, header):
        name = dataset+'/'+('t10k' if test else 'train')+'-'+file+'.gz'
        with gzip.open(checked(root,name),'rb') as f:
            if f.read(4*len(header)) != struct.pack('>'+'I'*len(header), *header):
                raise ValueError(name)
            return np.frombuffer(f.read(),np.uint8).reshape(header[1:])
    return idx('images-idx3-ubyte',(2051,n,28,28))[:,None],idx('labels-idx1-ubyte',(2049,n)),np.zeros(n,np.uint8)

@lru_cache(None)
def classes(root,dataset,task):
    _,y,c = raw(root,dataset)
    labels = np.unique(y[c==task])
    if len(labels) != (5 if dataset=='cifar' else 10):
        raise ValueError(task)
    return tuple(map(int,labels))

def ids_for(root,dataset,task=0,split='train',shots=None,seed=0,*,pilot=False):
    if split not in ('train','val','test'):
        raise ValueError(split)
    _,y,c = raw(root,dataset,split=='test')
    labels = classes(root,dataset,task)
    if split=='test':
        return np.flatnonzero(c==task).astype(np.int64)
    groups=[]
    nval = 100 if dataset=='cifar' else 500
    for label in labels:
        rows = np.flatnonzero((c==task)&(y==label)).astype(np.int64)
        def shuffle(a, salt):
            rng = np.random.PCG64([7331,DOMAINS.index(dataset),task,label,salt])
            return a[np.argsort(rng.random_raw(len(a)),kind='stable')]
        rows = shuffle(rows,0)
        if split=='val':
            groups.append(rows[:nval])
        else:
            eligible = shuffle(rows[nval:],seed+1)
            if dataset=='cifar' and shots is not None and not pilot:
                eligible = eligible[~np.isin(eligible,VAL_COLLISIONS)]
            if shots is not None and not 0 < shots <= len(eligible):
                raise ValueError(shots)
            groups.append(eligible[:shots])
    return np.sort(np.concatenate(groups))

def load(root,dataset,task=0,split='train',shots=None,seed=0):
    ids = ids_for(root,dataset,task,split,shots,seed)
    x,y,c = raw(root,dataset,split=='test')
    labels = np.asarray(classes(root,dataset,task))
    target = np.searchsorted(labels,y[ids]).astype(np.int64)
    if not np.array_equal(labels[target],y[ids]):
        raise ValueError('fine labels')
    return x[ids],target,ids

def idhash(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i8').tobytes()).hexdigest()

