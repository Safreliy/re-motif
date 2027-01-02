"""Hard S19-style projected residuals and deployed FP16 factors for Q12 A."""

from hashlib import sha256
import struct
import torch
from torch import nn

HEADER = struct.Struct("<4sB3x32s32s")
BODY = 3072 * 512
CAP = BODY + HEADER.size
RANKS = (52, 52) + (51,) * 10
PAD = BODY - sum(RANKS) * 1280 * 2
SHAPE = (6, 2, 1024, 256)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def fingerprint(*models):
    h = sha256()
    for model in models:
        for name, value in model.state_dict().items():
            h.update(str((name, value.shape, value.dtype)).encode())
            h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Patch(nn.Module):
    def __init__(self, bank, kind, base_sha, seed):
        super().__init__()
        self.kind = kind
        self.tag = ("address", "lowrank").index(kind)
        self.binding = bytes.fromhex(base_sha)
        require(len(self.binding) == 32, "base SHA")
        self.bank = bank.eval().requires_grad_(False)
        self.enabled = True
        self.base = bank().detach()
        require(
            tuple(self.base.shape) == SHAPE and bank.ids.shape == (3072, 2, 512), "ABI"
        )
        require(torch.equal(self.base, bank.decode(bank.ids)), "base decode")
        device = self.base.device
        if not self.tag:
            self.ids = bank.ids.clone()
            self.residual = nn.Parameter(torch.zeros_like(self.base))
            self.books = tuple(
                b.contiguous().bmm(bank.maps) for b in bank.book.unbind(1)
            )
        else:
            rng = torch.Generator(device=device).manual_seed(seed + 190000)
            self.factors = nn.ParameterList()
            for n, r in ((2, 52), (10, 51)):
                self.factors.append(
                    nn.Parameter(torch.zeros(n, 1024, r, device=device))
                )
                self.factors.append(
                    nn.Parameter(
                        torch.empty(n, r, 256, device=device).uniform_(
                            -1 / 16, 1 / 16, generator=rng
                        )
                    )
                )

    def forward(self):
        if not self.enabled:
            return self.base
        if not self.tag:
            return self.bank.decode(self.ids) + (self.residual - self.residual.detach())
        a, b, c, d = (v.half().float() for v in self.factors)
        return self.base + torch.cat([a.bmm(b), c.bmm(d)]).view(SHAPE)

    @torch.no_grad()
    def project(self):
        if self.tag:
            return
        # Coordinate descent in mapped weight space. Retain sub-cell residual.
        residual = self.residual.view(3072, 512, 2)
        for ids, book in zip(self.ids.unbind(1), self.books):
            current = book.gather(1, ids.unsqueeze(-1).expand(-1, -1, 2))
            target = residual + current
            dist = torch.baddbmm(
                book.square().sum(-1)[:, None, :],
                target,
                book.transpose(1, 2),
                alpha=-2,
            )
            ids.copy_(dist.argmin(-1))
            residual.copy_(target - book.gather(1, ids.unsqueeze(-1).expand(-1, -1, 2)))

    @torch.no_grad()
    def snapshot(self):
        if not self.tag:
            return (self.ids[:, 0] | (self.ids[:, 1] << 4)).byte()
        return torch.cat([p.flatten() for p in self.factors]).half()

    def encode(self, snapshot=None):
        x = self.snapshot() if snapshot is None else snapshot
        body = x.cpu().numpy().astype("<f2" if self.tag else "u1", copy=False).tobytes()
        if self.tag:
            body += bytes(PAD)
        require(len(body) == BODY, "payload")
        return (
            HEADER.pack(b"Q12B", self.tag, self.binding, sha256(body).digest()) + body
        )

    @torch.no_grad()
    def restore(self, raw):
        body = raw[HEADER.size :]
        require(
            len(raw) == CAP
            and raw[: HEADER.size]
            == HEADER.pack(b"Q12B", self.tag, self.binding, sha256(body).digest()),
            "header",
        )
        if self.tag:
            require(body[-PAD:] == bytes(PAD), "padding")
            vals = torch.frombuffer(bytearray(body[:-PAD]), dtype=torch.float16)
            require(torch.isfinite(vals).all(), "factor")
            for p in self.factors:
                p.copy_(vals[: p.numel()].view_as(p))
                vals = vals[p.numel() :]
        else:
            codes = torch.frombuffer(bytearray(body), dtype=torch.uint8).view(3072, 512)
            self.ids[:, 0].copy_(codes & 15)
            self.ids[:, 1].copy_(codes >> 4)
            self.residual.zero_()
        require(self.encode() == raw, "noncanonical")
