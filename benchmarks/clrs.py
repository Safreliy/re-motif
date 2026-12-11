"""Input/output adapter for CLRS-30 MASK_ONE algorithms with official splits."""

import json
from pathlib import Path

import torch

SPEC = json.loads(Path(__file__).with_name("protocol.json").read_text())["clrs"]


def adapt_batch(algorithm, features, outputs):
    """Broadcast graph inputs over nodes. Keep hint and length data outside the model."""
    inputs = {point.name: torch.asarray(point.data, dtype=torch.float32, copy=True) for point in features.inputs}
    keys = inputs["key"]
    positions = inputs["pos"]
    has_target = "target" in inputs
    targets = inputs["target"].reshape(-1, 1).expand_as(keys) if has_target else torch.zeros_like(keys)
    x = torch.stack((keys, positions, targets, torch.full_like(keys, float(has_target))), dim=-1)
    output = SPEC["algorithms"][algorithm]
    labels = tuple(point for point in outputs if point.name == output)
    if len(labels) != 1:
        raise ValueError(f"Expected one MASK_ONE output named {output}")
    mask = torch.asarray(labels[0].data, dtype=torch.float32, copy=True)
    if mask.shape != keys.shape or not ((mask == 0) | (mask == 1)).all() or not (mask.sum(-1) == 1).all():
        raise ValueError(f"Invalid MASK_ONE target for {algorithm}")
    return x, mask


def official_batches(folder, algorithm, split, batch_size, *, allow_test=False):
    """Read each official trajectory once, truncating the repeating final batch."""
    if split == "test" and not allow_test:
        raise PermissionError("Official test data require a frozen evaluation")
    if algorithm not in SPEC["algorithms"] or split not in SPEC["official_splits"]:
        raise ValueError("Unknown predeclared CLRS algorithm or split")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    import clrs

    dataset, count, _ = clrs.create_dataset(str(folder), algorithm, split, batch_size)
    expected_count, length = SPEC["official_splits"][split]
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} official trajectories, got {count}")
    remaining = count
    for features, outputs in dataset.as_numpy_iterator():
        x, y = adapt_batch(algorithm, features, outputs)
        if x.shape[1] != length:
            raise ValueError(f"Expected official length {length}, got {x.shape[1]}")
        take = min(len(y), remaining)
        yield x[:take], y[:take]
        remaining -= take
        if not remaining:
            return


def accuracy(logits, target):
    """Official MASK_ONE scoring after argmax decoding over nodes."""
    return (logits.argmax(dim=-1) == target.argmax(dim=-1)).float().mean().item()


def meta_episode(batches, placement, *, episode_id, seed, support=32, query=128):
    """Select disjoint trajectories; caller supplies one named algorithm and length."""
    from nsgraph.training import Episode

    xs, ys = zip(*batches, strict=True)
    x, y = torch.cat(xs), torch.cat(ys)
    if min(support, query) < 1 or support + query > len(y):
        raise ValueError("Invalid support/query sizes for CLRS split")
    generator = torch.Generator().manual_seed(seed + episode_id)
    order = torch.randperm(len(y), generator=generator)
    support_ids, query_ids = order[:support], order[support:support + query]
    return (Episode(x[support_ids], y[support_ids], x[query_ids], y[query_ids], placement),
            {"support_ids": support_ids.tolist(), "query_ids": query_ids.tolist()})


class NodeProcessor(torch.nn.Module):
    """Finite unroll of a width-four permutation-equivariant array processor."""

    def __init__(self, variant, *, iterations=4, staged=False):
        super().__init__()
        from .models import PORT_WIDTH, make_model

        if iterations < 1:
            raise ValueError("CLRS processor needs a positive iteration count")
        self.iterations = iterations
        self.width = PORT_WIDTH
        if staged:
            from .staged import make_staged_model

            make_model = make_staged_model
        self.processor = make_model(variant, 4 + 2 * self.width, self.width)
        self.decoder = torch.nn.Linear(self.width, 1)

    def initial_boundary(self, placement):
        return self.processor.initial_boundary(placement)

    def forward(self, x, placement, boundary):
        state = x.new_zeros((*x.shape[:-1], self.width))
        for _ in range(self.iterations):
            context = state.mean(dim=1, keepdim=True).expand_as(state)
            features = torch.cat((x, state, context), dim=-1)
            state = self.processor(features, placement, boundary)
        return self.decoder(state).squeeze(-1)

    def accounting(self, placement, length):
        from .models import accounting

        counts = accounting(self.processor, placement)
        decoder_size = sum(p.numel() for p in self.decoder.parameters())
        counts.update(decoder=decoder_size, prior_total=counts["prior_total"] + decoder_size,
                      iterations=self.iterations, length=length,
                      affine_macs_per_trajectory=(self.iterations * counts["affine_macs_per_example"]
                                                  + self.width) * length)
        return counts
