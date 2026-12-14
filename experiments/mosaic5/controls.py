"""Full RGB baselines, trained from scratch on each support."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def cnn(classes):
    layers = []
    prev = 3
    for width in (32, 64, 96):
        layers.extend([nn.Conv2d(prev, width, 3, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
        prev = width
    return nn.Sequential(*layers, nn.AvgPool2d(2), nn.Flatten(), nn.Linear(384, classes))


def augment(x, generator, record=None):
    # NHWC gather from padded images, independent random flip/crop per image.
    n = len(x)
    delta = torch.randint(9, (2,n,1,1), device=x.device, generator=generator)
    rev = torch.rand((n,1,1), device=x.device, generator=generator) < .5
    if record is not None:
        record[:2].copy_(delta.reshape(2,n))
        record[2].copy_(rev.reshape(n))
    axis = torch.arange(32, device=x.device)
    xx = delta[0] + torch.where(rev, 31-axis, axis)
    yy = delta[1] + axis[:,None]
    return F.pad(x, (4,)*4, mode="reflect").permute(0,2,3,1)[
        torch.arange(n, device=x.device)[:,None,None], yy, xx].permute(0,3,1,2)


def train_cnn(x, y, classes, seed, aug=False, steps=400, batch=128,schedule=None):
    torch.manual_seed(seed)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    aug_rng = torch.Generator(device=x.device).manual_seed(seed+1234567)
    model = cnn(classes).to(x.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01, fused=True)
    x = x.contiguous(memory_format=torch.channels_last)
    for i in range(steps):
        opt.param_groups[0]["lr"] = .0015*(1+math.cos(math.pi*i/steps))
        ix = (torch.randint(len(x),(batch,),generator=generator,device=x.device)
              if schedule is None else schedule[i])
        batch_x = x[ix]
        if aug:
            batch_x = augment(batch_x, aug_rng)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(batch_x), y[ix])
        loss.backward()
        opt.step()
    return model.eval()


def q4(x, y, classes):
    # Solve the smaller ridge system. Bias is not regularized.
    x = x.flatten(1)
    mu = x.mean(0)
    z = x - mu
    target = F.one_hot(y,classes).float()
    gram = z @ z.T if len(z) <= z.shape[1] else z.T @ z
    gram.diagonal().add_(.1*len(z))
    w = (z.T @ torch.linalg.solve(gram,target) if len(z) <= z.shape[1]
         else torch.linalg.solve(gram,z.T @ target))
    scale = w.abs().amax(0).clamp_min(1e-12)/7
    q = (w/scale).round().clamp(-7,7).to(torch.int8)
    return dict(q=q,scale=scale,bias=target.mean(0)-mu@(q*scale))


def predict_q4(x, q, scale, bias):
    return x.flatten(1) @ (q*scale) + bias


def flat_features(x):
    return F.avg_pool2d(x,4).flatten(1)
