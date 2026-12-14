"""Compare FP64 predecoded sparse and dense executors on a single CPU thread."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

import damage
import reference


class Dense:
    def __init__(self,net,x):
        w,l,c = net["W"],net["L"],net["C"]
        self.x = np.ascontiguousarray(x.T,dtype=np.float64)
        self.a = np.zeros((l,2*w,w))
        self.b = np.zeros((l,w,2*w))
        self.head = np.ascontiguousarray(np.asarray(net["head"]).T)
        self.bias = np.array(net["bias"])[:,None]
        self.h = np.empty((2*w,len(x)))
        self.z = np.empty((w,len(x)))
        self.out = np.empty((c,len(x)))
        idx = np.arange(w)
        for j,((src,dst),weights) in enumerate(zip(reference.wiring(net),reference.decode(net))):
            for k in range(2):
                self.a[j,2*idx+k,idx] = weights[:,0,k,0]
                self.a[j,2*idx+k,src] = weights[:,0,k,1]
                self.b[j,idx,2*idx+k] = weights[:,1,0,k]/np.sqrt(2.)
                self.b[j,dst,2*idx+k] = weights[:,1,1,k]/np.sqrt(2.)

    def __call__(self):
        x = self.x
        for a,b in zip(self.a,self.b):
            np.matmul(a,x,out=self.h)
            np.tanh(self.h,out=self.h)
            np.matmul(b,self.h,out=self.z)
            np.tanh(self.z,out=self.z)
            x = self.z
        np.matmul(self.head,x,out=self.out)
        self.out += self.bias
        return self.out.T


def measure(funcs):
    rng = random.Random(123009)
    rows = {k:[] for k in funcs}
    steps = {}
    for k,f in funcs.items():
        for _ in range(20):
            f()
        tic = time.perf_counter_ns()
        for _ in range(5):
            f()
        steps[k] = max(5,min(1000,round(50.e6/(time.perf_counter_ns()-tic))))
    for _ in range(15):
        order = list(funcs)
        rng.shuffle(order)
        for k in order:
            f = funcs[k]
            n = steps[k]
            tic = time.perf_counter_ns()
            for _ in range(n):
                f()
            rows[k].append((time.perf_counter_ns()-tic)/n/1000)
    return {k:dict(n=steps[k],us=values,median=float(np.median(values))) for k,values in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("so")
    parser.add_argument("models",type=Path)
    parser.add_argument("--id",default="p1_cifar_hl_100_cifar_20_0_12")
    args = parser.parse_args()
    obj = next(r for r in damage.records(args.models) if r["id"]==args.id)
    x,_,_ = damage.query(args.root,"val",12,obj["W"])
    report = dict(cpu=next(l.split(":",1)[-1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                            if l.startswith("model name")),python=platform.python_version(),numpy=np.__version__,
                  id=args.id,source_hash=hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest(),
                  batches={})
    for b in (1,32,256):
        batch = x[:b]
        sparse = damage.Static(args.so,obj,batch)
        dense = Dense(obj,batch)
        expected = reference.infer(obj,batch)
        results = {}
        for key,net in (("dense",dense),("sparse",sparse)):
            np.testing.assert_allclose(net(),expected,rtol=1e-10,atol=1e-10)
            results[key+"_resident"] = sum(a.nbytes for a in vars(net).values() if isinstance(a,np.ndarray))
        results.update(measure(dict(dense=dense,sparse=sparse,
                                    compile_dense=lambda:Dense(obj,batch),
                                    compile_sparse=lambda:damage.Static(args.so,obj,batch))))
        report["batches"][b] = results
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
