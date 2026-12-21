"""CPU verification of 7321ab96 address map and finite BF16 scale products, no GPU."""
import sys
import hashlib
from pathlib import Path
import numpy as np
import torch
from mosaic19.controls.packed_dp import unpack


def check(kernel):
    if hashlib.sha256(kernel.read_bytes()).hexdigest()!='7321ab96e27b03b1b1fc2aac4523f7d87b8e980ee5012f23ddae8ed247527ecd':
        raise ValueError('kernel digest')
    scales=np.arange(65536,dtype=np.uint16)
    scales=scales[(scales & 0x7f80)!=0x7f80]
    words=scales.astype(np.uint32)<<16
    f=words.view(np.float32)
    torch.set_num_threads(1)
    rng=np.random.default_rng(220202)
    count=0
    for bits,stride in ((2,2),(3,1),(4,4),(5,1),(6,2)):
        data=rng.integers(0,256,(257,bits*16),dtype=np.uint8)
        code=np.zeros((len(data),128),dtype=np.int32)
        col=np.arange(128)
        plane=16*stride
        addresses=set()
        for bit in range(0,bits,stride):
            idx=plane*(bit//stride)+col%plane
            shift=col//plane*stride
            code|=(((data[:,idx]>>shift)&((1<<stride)-1))<<bit)
            for s in range(stride):
                addresses.update(zip(idx,shift+s))
        if addresses!={(byte,bit) for byte in range(bits*16) for bit in range(8)}:
            raise ValueError('layout')
        mid=(2**(bits-1)-.5)
        reference=unpack(torch.from_numpy(data),torch.ones((len(data),1),dtype=torch.bfloat16),bits)
        np.testing.assert_array_equal(reference.float().numpy(),(code-mid).ravel())
        bins=np.arange(1<<bits,dtype=np.float32)-mid
        for first in range(0,len(scales),2048):
            part=f[first:first+2048,None]
            with np.errstate(over='ignore',under='ignore'):
                u=(part*bins).view(np.uint32)
            actual=((u+0x7fff+((u>>16)&1))>>16).astype(np.uint16)
            expected=torch.from_numpy(part).bfloat16()*torch.from_numpy(bins).bfloat16()
            np.testing.assert_array_equal(actual,expected.view(torch.uint16).numpy())
            count+=actual.size
    print(len(scales),'finite scale patterns,',count,'code-scale pairs,',257*128*5,'random unpack positions')


if __name__=='__main__':
    check(Path(sys.argv[1]))
