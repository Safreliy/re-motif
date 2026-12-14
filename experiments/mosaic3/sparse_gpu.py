"""Post-confirmation speed experiment. No optimizer, calibration or test selection.
Windows RTX with the NVRTC already shipped with the tested PyTorch environment.
"""
import argparse
import ctypes as ct
import hashlib
import math
import os
from pathlib import Path
import time

import torch

from bench import atomic, measure, stamp
from controls import pixels
from replay_rtx import records, unpack
import data

ptr = ct.c_void_p
u32 = ct.c_uint
size = ct.c_size_t


class Kernel:
    def __init__(self, filename='sparse_static.cu', name=b'sparse64'):
        torch.cuda.init()
        self.stream = ptr(torch.cuda.current_stream().cuda_stream)
        major,minor = torch.cuda.get_device_capability()
        src = Path(__file__).with_name(filename).read_bytes()
        dll = Path(torch.__file__).parent/'lib'/'nvrtc64_120_0.dll'
        nv = ct.WinDLL(str(dll))
        self.driver = ct.WinDLL('nvcuda.dll')
        program = ptr()
        self.check(nv.nvrtcCreateProgram(ct.byref(program),src,filename.encode(),0,None,None))
        flags = (ct.c_char_p*1)(f'--gpu-architecture=compute_{major}{minor}'.encode())
        try:
            status = nv.nvrtcCompileProgram(program,len(flags),flags)
            if status:
                n = size()
                nv.nvrtcGetProgramLogSize(program,ct.byref(n))
                log = ct.create_string_buffer(n.value)
                nv.nvrtcGetProgramLog(program,log)
                raise RuntimeError(log.value.decode())
            n = size()
            self.check(nv.nvrtcGetPTXSize(program,ct.byref(n)))
            ptx = ct.create_string_buffer(n.value)
            self.check(nv.nvrtcGetPTX(program,ptx))
        finally:
            nv.nvrtcDestroyProgram(ct.byref(program))
        self.module = ptr()
        self.func = ptr()
        self.check(self.driver.cuModuleLoadData(ct.byref(self.module),ptx))
        self.check(self.driver.cuModuleGetFunction(ct.byref(self.func),self.module,name))
        self.launch = self.driver.cuLaunchKernel
        self.launch.argtypes = [ptr,u32,u32,u32,u32,u32,u32,u32,ptr,ptr,ptr]

    @staticmethod
    def check(status):
        if status!=0:
            raise RuntimeError(f'CUDA error {status}')

    def bind(self,inputs,compiled):
        t,n,_ = inputs.shape
        assert inputs.shape==(t,n,64) and t in (1,4) and inputs.is_contiguous()
        assert all(t.is_cuda and t.is_contiguous() for t in compiled)
        out = inputs.new_empty(t,n,5)
        tensors = [inputs,*compiled,out]
        args = [ptr(t.data_ptr()) for t in tensors]+[ct.c_int(n)]
        params = (ptr*len(args))(*[ct.addressof(a) for a in args])

        def execute(_keep_args=args):
            # Keep the tensors alive and pass their existing stream-resident storage.
            self.check(self.launch(self.func,n,t,1,64,1,1,0,self.stream,params,None))
            return tensors[-1]
        return execute

    def close(self):
        torch.cuda.synchronize()
        self.check(self.driver.cuModuleUnload(self.module))


def compile_sparse(nets):
    assert all(n['W']==64 and n['L']==8 and n['C']==5 for n in nets)
    get = lambda key:torch.tensor([n[key] for n in nets],device='cuda')
    bank = torch.tensor(nets[0]['bank'],device='cuda')
    ids = get('indices')
    if nets[0]['hier']:
        ids = torch.tensor(nets[0]['defs'],device='cuda')[ids]
    w = bank[ids]
    w[:,:,:,1].div_(math.sqrt(2))
    weights = w.reshape(len(nets),8,64,8).transpose(2,3).contiguous()
    steps = torch.tensor([[d,2 if d==1 else 1,17,33] for d in (1,2,4,8)*2],device='cuda')
    src = (torch.arange(64,device='cuda')+
           steps[torch.arange(8,device='cuda')[:,None],get('routes')])%64
    return weights,src.int(),get('head').transpose(1,2).contiguous(),get('bias')


def timed_graph(f):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            f()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    t = stamp()
    with torch.cuda.graph(graph,stream=stream):
        output = f()
    capture = stamp()-t
    return dict(capture_s=capture,replay=measure(graph.replay),output_shape=list(output.shape))


def storage(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


@torch.inference_mode()
def compare(args):
    start = time.time()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    print('pid',os.getpid(),flush=True)
    x = torch.stack([pixels(torch.from_numpy(
        data.load(args.data,'cifar',t,'test')[0].copy()).cuda(),64) for t in range(16,20)])
    t = stamp()
    kernel = Kernel()
    result = dict(start=start,pid=os.getpid(),torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(),compile_s=stamp()-t,groups={},bench={})
    try:
        deploy = {b['id']:b for b in records(args.main,'models')}
        grouped = {}
        for r in records(args.main,'logs'):
            if r['phase']=='test' and r['shot']==20:
                grouped.setdefault(r['config']['id'],{})[r['task']] = r
        for name,group in sorted(grouped.items()):
            if time.time()-start>240:
                raise TimeoutError(name)
            rows = [group[t] for t in range(16,20)]
            nets = [deploy[r['id']] for r in rows]
            dense = unpack(nets,'cuda')
            sparse = compile_sparse(nets)
            expected = dense(x)
            actual = kernel.bind(x,sparse)()
            hashes = [hashlib.sha256(p.byte().cpu().numpy().tobytes()).hexdigest()
                      for p in expected.argmax(-1)]
            assert hashes==[r['pred_hash'] for r in rows]
            error = (expected-actual).abs()
            assert torch.isfinite(actual).all()
            result['groups'][name] = dict(max_abs=error.max().item(),mean_abs=error.mean().item(),
                changed=int((actual.argmax(-1)!=expected.argmax(-1)).sum()))
            if rows[0]['rep']==0 and rows[0]['seed']==200:
                for tasks in (1,4):
                    sample = nets[:tasks]
                    d = unpack(sample,'cuda')
                    sp = compile_sparse(sample)
                    bench = dict(dense_bytes=storage(d.buffers()),sparse_bytes=storage(sp),
                                 decode_sparse=measure(lambda:compile_sparse(sample),warm=3,count=5),
                                 decode_dense=measure(lambda:unpack(sample,'cuda'),warm=3,count=5))
                    for n in (1,32,256,500):
                        z = x[:tasks,:n].contiguous()
                        f = kernel.bind(z,sp)
                        ref,got = d(z),f()
                        bench[n] = dict(dense=measure(lambda:d(z)),sparse=measure(f),
                                        dense_graph=timed_graph(lambda:d(z)),
                                        max_abs=(ref-got).abs().max().item(),
                                        changed=int((ref.argmax(-1)!=got.argmax(-1)).sum()))
                    result['bench'][rows[0]['method']+'_'+str(tasks)] = bench
                print('bench',name,flush=True)
        assert len(grouped)==400
    finally:
        kernel.close()
    result.update(end=time.time())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('main',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    z=compare(a)
    atomic(a.output,z)
    print('changed',sum(s['changed'] for s in z['groups'].values()),'of',800000)
