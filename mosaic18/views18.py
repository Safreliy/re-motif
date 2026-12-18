"""Isolate contiguous FFN slices vs packing. No CUDA graph in either arm."""
import argparse
from types import MethodType
import os
import sys
if '--deterministic' in sys.argv:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

from pathlib import Path
import numpy as np
import torch
from .bench18 import batch_at, build_model, clean, emit, optimizer, training
from .check_graph18 import validate
from .accelerate18 import backward
from .optim_a import make_optimizer


class EagerControl:
    def __init__(self, model, x, y, amp, keep_logits):
        self.model, self.amp, self.prepare_s = model, amp, 0.

    def __call__(self, x, y):
        loss, self.logits = backward(self.model, x, y, self.amp)
        return loss


def sliced_matrices(self, i):
    for w, idx, start in zip((self.G,self.U,self.D),self.maps[i].unbind(-1),self.starts[i]):
        if start is None:
            yield w.index_select(0,idx).flatten(0,1)
        else:
            yield w.narrow(0,start,self.k).flatten(0,1)


def hybrid(model):
    model.ffn.use_views = False
    model.ffn.matrices = MethodType(sliced_matrices,model.ffn)


class HybridControl(EagerControl):
    def __init__(self, model, *args, **kwargs):
        hybrid(model)
        super().__init__(model,*args,**kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True)
    parser.add_argument('--data', type=Path, default=Path(r'D:\MosaicXV\extended'))
    parser.add_argument('--deterministic', action='store_true')
    parser.add_argument('--hybrid', action='store_true')
    parser.add_argument('--grouped', action='store_true')
    parser.add_argument('--lr', type=float, default=.0005)
    parser.add_argument('--ffn-lr', type=float)
    parser.add_argument('--local-lr', type=float)
    args = parser.parse_args()
    if not args.grouped and (args.ffn_lr or args.local_lr or args.lr != .0005):
        parser.error('custom rates require --grouped')
    def optim(model):
        if args.grouped:
            return make_optimizer(model,args.lr,True,args.ffn_lr,args.local_lr)
        return optimizer(model)
    torch.use_deterministic_algorithms(args.deterministic)

    def factory():
        return build_model(args.variant, 180701).cuda()

    train = torch.tensor(np.fromfile(args.data/'train.bin','<u2',count=8192*16+1)
                         .astype('int32'), device='cuda')
    batches = [batch_at(train, i+1, 16, 512) for i in range(16)]
    starts = factory().ffn.starts
    emit(variant=args.variant, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
         workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"), grouped=args.grouped,
         lr=args.lr,ffn_lr=args.ffn_lr,local_lr=args.local_lr,graph=False, hybrid=args.hybrid, deterministic=args.deterministic,
         slices=sum(s is not None for layer in starts for s in layer), starts=starts)
    passed = True
    for amp in (False, True):
        clean()
        check = batches if amp else [(x[:2], y[:2]) for x,y in batches[:4]]
        result = validate(factory, check, amp, optim, graph_cls=HybridControl if args.hybrid else EagerControl, views=not args.hybrid)
        emit(check='bf16' if amp else 'fp32', candidate='hybrid' if args.hybrid else 'eager_views', **result)
        passed &= result['passed']
    for i,views in enumerate((False,True,True,False)):
        clean()
        model = factory()
        model.ffn.use_views = views
        if views and args.hybrid:
            hybrid(model)
        result = training(model, batches, False, optim)
        emit(mode='train', batch=16, block=i, graph=False, views=views,
             diagnostic_only=not passed, **result)
        del model
    emit(eligible=passed)


if __name__ == '__main__':
    main()
