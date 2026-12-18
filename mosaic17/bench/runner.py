from time import perf_counter

import torch
import torch.nn.functional as F

from .paths import install


class Runner:
    """Fixed synthetic minibatch, including cross entropy, clipping and AdamW."""
    def __init__(self, model, inputs, path, mode, precision, warm):
        self.m = model.train(mode == "train")
        self.x, self.y = inputs
        self.mode = mode
        self.amp = precision == "bf16"
        self.graph = None
        self.past = None
        self.opt = None
        self.params = list(model.parameters())
        capture = path.endswith("+graph")
        install(self.m.ffn, path.removesuffix("+graph"))
        if self.m.training:
            self.opt = torch.optim.AdamW(self.params, lr=.00075, betas=(.9, .95),
                                         weight_decay=.1, fused=True, capturable=True)
        elif mode == "decode":
            with torch.no_grad(), self.autocast():
                self.past = self.m(self.x[:, :-1], use_cache=True)[1]
                self.x = self.x[:, -1:]
        for _ in range(warm):
            self.step()
        if capture:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.output = self.step()
            self.graph.replay()

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp)

    def step(self):
        if not self.m.training:
            with torch.no_grad(), self.autocast():
                return self.m(self.x, use_cache=True, past=self.past)
        self.opt.zero_grad(set_to_none=True)
        with self.autocast():
            logits = self.m(self.x)
            loss = F.cross_entropy(logits.flatten(0, 1), self.y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, 1.)
        self.opt.step()
        return logits.detach(), loss.detach()

    def run(self):
        if self.graph is None:
            return self.step()
        self.graph.replay()
        return self.output

    @torch.no_grad()
    def reset(self, weights):
        if self.opt is None:
            return
        for p, initial in zip(self.params, weights, strict=True):
            p.copy_(initial)
            for val in self.opt.state[p].values():
                val.zero_()

    def snapshot(self, weights):
        self.reset(weights)
        logits, _ = self.run()
        result = {"logits": [logits.clone()]}
        if self.opt is not None:
            result.update(grad=[p.grad.clone() for p in self.params],
                          delta=[p.detach()-q for p, q in zip(self.params, weights)])
        return result

    def measure(self, n):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(n):
            self.run()
        torch.cuda.synchronize()
        elapsed = perf_counter()-start
        return dict(seconds=elapsed, iterations=n, tok_s=n*self.x.numel()/elapsed)
