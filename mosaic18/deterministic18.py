"""Control eager/eager noise before testing graphs with deterministic kernels."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from . import bench18
from .accelerate18 import backward


class EagerControl:
    def __init__(self, model, x, y, amp, keep_logits):
        self.model, self.amp, self.prepare_s = model, amp, 0.

    def __call__(self, x, y):
        loss, self.logits = backward(self.model, x, y, self.amp)
        return loss


def controlled(factory, batches, amp, optimizer, views):
    # bench18 invokes FP32 first. Baseline on default kernels (same cuBLAS
    # workspace config throughout this process), then deterministic comparison.
    torch.use_deterministic_algorithms(False)
    if amp:
        result = original(factory, batches, amp, optimizer, graph_cls=EagerControl)
        bench18.emit(control='eager_eager_bf16', **result)
        bench18.clean()
    torch.use_deterministic_algorithms(True)
    return original(factory, batches, amp, optimizer, views=views)


original = bench18.validate
if __name__ == '__main__':
    bench18.emit(deterministic=True, workspace=os.environ['CUBLAS_WORKSPACE_CONFIG'])
    bench18.validate = controlled
    bench18.main()
