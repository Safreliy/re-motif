"""Independent baselines, one model per task, on exactly the same pooled pixels."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def grid(width):
    h = 2 ** (int(math.log2(width))//2)
    assert width % h == 0
    return h, width//h


def pixels(x, width):
    return F.adaptive_avg_pool2d(x.float().mean(1, keepdim=True)/127.5-1, grid(width)).flatten(1)


class Control(nn.Module):
    def __init__(self, method, seeds, W, C):
        super().__init__()
        self.method, self.W, self.C = method, W, C
        self.T = len(seeds)
        rng = [torch.Generator().manual_seed(seed) for seed in seeds]

        def weights(n, *shape):
            return nn.Parameter(torch.stack([
                torch.randn(shape, generator=g)*math.sqrt(2/n) for g in rng]))

        def zeros(n):
            return nn.Parameter(torch.zeros(self.T, 1, n))

        d = W
        if method == 'cnn':
            self.conv1, self.b1 = weights(9, 8, 1, 3, 3), zeros(8)
            self.conv2, self.b2 = weights(72, 16, 8, 3, 3), zeros(16)
            d = 16*W//16
        elif method == 'mlp':
            self.w, self.b = weights(W, W, 64), zeros(64)
            d = 64
        else:
            assert method == 'head'
        self.head, self.bias = weights(d*2, d, C), zeros(C)

    def forward(self, x, **unused):
        if self.method == 'cnn':
            z = x.transpose(0, 1).reshape(-1, self.T, *grid(self.W))
            for w, b in [(self.conv1,self.b1), (self.conv2,self.b2)]:
                z = F.conv2d(z, w.flatten(0,1), b.flatten(), padding=1, groups=self.T)
                z = F.max_pool2d(z.relu(), 2)
            x = z.reshape(len(z), self.T, -1).transpose(0, 1)
        elif self.method == 'mlp':
            x = (x.bmm(self.w)+self.b).relu()
        return x.bmm(self.head)+self.bias

    def cost(self):
        mac = self.W*self.C
        if self.method == 'cnn':
            mac += self.W*(72+16*72//4)
        elif self.method == 'mlp':
            mac = (self.W+self.C)*64
        return dict(mac=mac, params=sum(p.numel() for p in self.parameters())//self.T)
