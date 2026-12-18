"""Fixed-shape CUDA replay. Optimizer, schedule and clipping stay eager."""
import time
import torch
import torch.nn.functional as F


def backward(model, x, target, amp):
    model.zero_grad(set_to_none=True)
    with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=amp):
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), target.long().flatten())
    loss.backward()
    return loss.detach(), logits.detach()


class TrainGraph:
    """Use only with deterministic forward, static parameter usage and no mutable state.
    Output and gradients are overwritten by next replay. Never replace .grad tensors.
    """
    def __init__(self, model, x, y, amp=True, keep_logits=False):
        start = time.perf_counter()
        assert x.is_cuda and x.device == y.device
        self.x, self.y = x.clone(), y.clone()
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                backward(model, self.x, self.y, amp)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss, logits = backward(model, self.x, self.y, amp)
        if keep_logits:
            self.logits = logits
        torch.cuda.synchronize()
        self.prepare_s = time.perf_counter() - start

    def __call__(self, x, y):
        if x.shape != self.x.shape or y.shape != self.y.shape:
            raise ValueError("CUDA graph input shape changed")
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        return self.loss
