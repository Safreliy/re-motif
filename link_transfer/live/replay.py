"""CPU replay of Live I's blinded 4×4 factor-pair experiment."""
import argparse
import itertools
import json
import math
from pathlib import Path
import struct
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F


D = 8
K = 4
TASKS = K * K
GRID = tuple(itertools.product(range(K), repeat=2))
PERMS = tuple(itertools.permutations(range(K)))
ARMS = ("evolving", "static", "private", "dense")
SEEDS = (24109, 31481, 48121)
MAGIC = b"NMOSAICE"
DTYPES = {"u8": torch.uint8, "bf16": torch.bfloat16}


def curves(x, w):
    return x + 0.65 * torch.bmm(w, x.unsqueeze(-1)).squeeze(-1).tanh()


def spin(x, theta):
    a, b = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    c, s = theta.cos(), theta.sin()
    return torch.stack((c * a - s * b, s * a + c * b), dim=-1).flatten(-2)


def examples(n, generator):
    vec = torch.randn(TASKS, n, D, generator=generator)
    context = torch.tensor(GRID).unsqueeze(1).expand(-1, n, -1)
    factors = F.one_hot(context, K).float().flatten(-2)
    return torch.cat((vec, factors), dim=-1)


@torch.inference_mode()
def extraction(student, true_parts, x_match, x_fresh):
    learned = student.bank
    def costs(x):
        expected = (x.unsqueeze(0) @ true_parts.transpose(1, 2)).tanh()
        observed = (x.unsqueeze(0) @ learned.transpose(1, 2)).tanh()
        return (expected[:, None] - observed[None]).square().mean(dim=(2, 3)) / (
            expected.square().mean(dim=(1, 2))[:, None].clamp_min(1e-9)
        )
    match = costs(x_match)
    permutation = min(itertools.permutations(range(K)), key=lambda p: sum(match[i, j].item() for i, j in enumerate(p)))
    fresh = costs(x_fresh)
    return dict(match_ratio=sum(match[i, j].item() for i, j in enumerate(permutation)) / K,
                fresh_ratio=sum(fresh[i, j].item() for i, j in enumerate(permutation)) / K,
                evaluator_bank_permutation=list(permutation))


def encode(sections, layers, kind, model_sha256):
    metadata = {"version": 1, "layers": list(layers), "kind": kind, "model_sha256": model_sha256}
    parts = []
    descriptors = []
    for name, tensor in sorted(sections.items()):
        tensor = tensor.detach().contiguous()
        dtype = next(key for key, value in DTYPES.items() if value == tensor.dtype)
        descriptors.append([name, dtype, list(tensor.shape), tensor.nbytes])
        parts.append(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    header = json.dumps({**metadata, "tensors": descriptors}, separators=(",", ":")).encode()
    return b"".join((struct.pack("<8sI", MAGIC, len(header)), header, *parts))


def decode(payload):
    if len(payload) < 12:
        raise ValueError("truncated E overlay header")
    magic, size = struct.unpack_from("<8sI", payload)
    if magic != MAGIC or size > len(payload) - 12:
        raise ValueError("bad E overlay header")
    header = json.loads(payload[12:12 + size])
    if header["version"] != 1:
        raise ValueError("unsupported E overlay version")
    cursor = size + 12
    sections = {}
    for name, label, shape, nbytes in header["tensors"]:
        dtype = DTYPES[label]
        stop = cursor + nbytes
        if name in sections or stop > len(payload) or nbytes <= 0:
            raise ValueError("invalid E overlay section")
        sections[name] = torch.frombuffer(bytearray(payload[cursor:stop]), dtype=dtype).reshape(shape)
        cursor = stop
    if cursor != len(payload):
        raise ValueError("trailing E overlay bytes")
    return header, sections


class FactorStudent(nn.Module):
    def __init__(self, arm, seed, init):
        super().__init__()
        self.arm = arm
        rng = torch.Generator().manual_seed(seed)
        if arm == "dense":
            self.dense = nn.Sequential(nn.Linear(D + 2 * K, 12), nn.Tanh(), nn.Linear(12, D))
            with torch.no_grad():
                for p in self.dense.parameters():
                    p.copy_(torch.randn(p.shape, generator=rng) * 0.15)
        elif arm == "private":
            self.u = nn.Parameter(torch.randn(TASKS, D, generator=rng) * 0.18)
            self.v = nn.Parameter(torch.randn(TASKS, D, generator=rng) * 0.18)
            self.gain = nn.Parameter(torch.ones(TASKS, 2))
        else:
            maps = torch.stack([torch.randperm(K, generator=rng) for _ in range(2)])
            self.register_buffer("maps", maps)
            scale = 0.03 if init == "small" else 0.22
            self.bank = nn.Parameter(torch.randn(K, D, D, generator=rng) * scale)
            self.p = nn.Parameter(torch.zeros(K, D // 2))
            self.r = nn.Parameter(torch.zeros(K, D // 2))
            self.local = nn.Parameter(torch.zeros(K, D))
        if arm != "dense":
            self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x, maps=None, overrides=None, lesion=None):
        if self.arm == "dense":
            return self.dense(x)
        a = x[:, D:D + K].argmax(dim=1)
        b = x[:, D + K:].argmax(dim=1)
        z = x[:, :D]
        task = a * K + b
        if self.arm == "private":
            for depth in range(2):
                component = ((z * self.u[task]).sum(dim=-1, keepdim=True) * self.v[task]).tanh()
                z = z + 0.65 * self.gain[task, depth, None] * component
            return z * self.scale
        maps = self.maps if maps is None else maps
        links = torch.stack((maps[0, a], maps[1, b]), dim=1)
        if overrides is not None:
            override = overrides[task]
            links = torch.where(override >= 0, override, links)
        bank = self.bank
        if lesion is not None:
            bank = bank * (torch.arange(K) != lesion)[:, None, None]
        h = curves(spin(z, self.p[a]), bank[links[:, 0]])
        y = spin(curves(h, bank[links[:, 1]]), self.r[b])
        return self.scale * y + self.local[b] * z


@torch.inference_mode()
def losses(student, x, y, tasks, **extra):
    x, y = x[list(tasks)], y[list(tasks)]
    pred = student(x.flatten(0, 1), **extra).unflatten(0, x.shape[:2])
    return (pred - y).square().mean(dim=(1, 2))


@torch.inference_mode()
def propose(student, x, y, seen, step, move):
    before = losses(student, x, y, seen).mean().item()
    scored = []
    for stage in range(2):
        for a, b in itertools.combinations(range(K), 2):
            trial = student.maps.clone()
            trial[stage, [a, b]] = trial[stage, [b, a]]
            candidate = losses(student, x, y, seen, maps=trial).mean().item()
            scored.append((candidate, stage, a, b, trial))
    best, stage, a, b, trial = min(scored, key=lambda row: row[0])
    # One bounded exploratory edit ensures a direct comparison with the static control.
    # The second opportunity applies only if it improves held-out fit utility.
    applied = move and (step == 1 or best + 1e-4 < before)
    if applied:
        student.maps.copy_(trial)
    return dict(event=step, applied=applied, candidates=len(scored), stage=stage,
                factor_pair=[a, b], utility_before=before, utility_after=best)


@torch.inference_mode()
def physical(student):
    parts = {key: value.detach().bfloat16() for key, value in student.named_parameters()}
    if hasattr(student, "maps"):
        parts["maps"] = student.maps.to(torch.uint8)
    body = encode(parts, (), "synthetic-hidden-factor", "0" * 64)
    _, recovered = decode(body)
    for key, param in student.named_parameters():
        param.copy_(recovered[key].float())
    if hasattr(student, "maps"):
        student.maps.copy_(recovered["maps"].long())
    return len(body)


@torch.inference_mode()
def diagnostic(student, teacher_parts, teacher_links, frames, labels, match, fresh, seen, unseen):
    fit = extraction(student, teacher_parts, match, fresh)
    chosen = 0
    true_part = fit["evaluator_bank_permutation"].index(chosen)
    dependent = [task for task in seen if true_part in teacher_links[task].tolist()]
    unrelated = [task for task in seen if task not in dependent]
    baseline = losses(student, frames["test"], labels["test"], seen)
    injury = losses(student, frames["test"], labels["test"], seen, lesion=chosen) - baseline
    match_injury = losses(student, frames["test"], labels["test"], seen, lesion=1) - baseline
    def subset(item, tasks):
        return item[[seen.index(i) for i in tasks]].mean().item() if tasks else None
    candidates = []
    for p, r in itertools.product(PERMS, repeat=2):
        maps = torch.tensor((p, r))
        support = losses(student, frames["support"], labels["support"], unseen, maps=maps).mean().item()
        candidates.append((support, maps))
    best_maps = min(candidates, key=lambda item: item[0])[1]
    overrides = torch.full((TASKS, 2), -1, dtype=torch.long)
    for task in unseen:
        options = []
        for a, b in GRID:
            trial = overrides.clone()
            trial[task] = torch.tensor((a, b))
            score = losses(student, frames["support"], labels["support"], [task], overrides=trial).item()
            options.append((score, trial))
        overrides = min(options, key=lambda item: item[0])[1]
    return dict(
        extraction=fit, teacher_dependent_tasks=len(dependent), unrelated_tasks=len(unrelated), lesion_id=chosen,
        hazard_dependent=subset(injury, dependent), hazard_unrelated=subset(injury, unrelated),
        matched_lesion_dependent=subset(match_injury, dependent),
        factor_link_candidates=len(candidates), task_override_candidates=len(GRID) * len(unseen),
        task_override_incremental_bytes=3 * len(unseen),
        support_examples_per_task=frames["support"].shape[1],
        transfer_factor_query=losses(student, frames["query"], labels["query"], unseen, maps=best_maps).mean().item(),
        transfer_factor_seen=losses(student, frames["test"], labels["test"], seen, maps=best_maps).mean().item(),
        transfer_override_query=losses(student, frames["query"], labels["query"], unseen, overrides=overrides).mean().item(),
        transfer_override_seen=losses(student, frames["test"], labels["test"], seen, overrides=overrides).mean().item(),
    )


def teacher(frames, seen, seed):
    rng = torch.Generator().manual_seed(seed + 830211)
    parts = F.normalize(torch.randn(36, D, D, generator=rng), dim=(1, 2)) * math.sqrt(D)
    a, b = torch.tensor(GRID).T
    maps = torch.stack([torch.randperm(K, generator=rng) for _ in range(2)])
    shared = torch.stack([maps[0, a], maps[1, b]], dim=1)
    private = torch.arange(4, 36).reshape(-1, 2)
    p = torch.randn(16, D // 2, generator=rng) * .22
    r = torch.randn(16, D // 2, generator=rng) * .22
    local = torch.randn(16, D, generator=rng) * .07
    for level in (1., .5, 0.):
        labels = {}
        for key, frame in frames.items():
            n = frame.shape[1]
            x = frame[..., :D].flatten(0, 1)
            inp = spin(x, p.repeat_interleave(n, dim=0))
            w = level * parts[shared] + (1 - level) * parts[private]
            mid = curves(inp, w[:, 0].repeat_interleave(n, 0))
            out = curves(mid, w[:, 1].repeat_interleave(n, 0))
            labels[key] = (spin(out, r.repeat_interleave(n, 0)) +
                           x * local.repeat_interleave(n, 0)).unflatten(0, (16, n))
        scale = labels["train"][list(seen)].square().mean().sqrt()
        yield level, {k: v / scale for k, v in labels.items()}, parts[:4], shared


@torch.no_grad()
def transfer(student, frames, labels, seen, unseen):
    original = student.maps.clone()
    baseline = losses(student, frames["test"], labels["test"], seen)
    queries = {}
    for count in (0, 4, 16):
        override = torch.full((16, 2), -1, dtype=torch.long)
        if count:
            for task in unseen:
                def score(path):
                    override[task] = torch.tensor(path)
                    return losses(student, frames["support"][:, :count],
                                         labels["support"][:, :count], [task],
                                         overrides=override).item()
                override[task] = torch.tensor(min(GRID, key=score))
        error = losses(student, frames["query"], labels["query"], unseen, overrides=override)
        old = losses(student, frames["test"], labels["test"], seen, overrides=override)
        assert torch.equal(old, baseline) and torch.equal(student.maps, original)
        queries[count] = error.mean().item()
    return queries


def run():
    records = []
    for shift, seed in enumerate(SEEDS):
        unseen = tuple(i for i, (a, b) in enumerate(GRID) if b == (a + shift) % K)
        seen = tuple(i for i in range(TASKS) if i not in unseen)
        rng = torch.Generator().manual_seed(seed + 34711)
        frames = {
            name: examples(n, rng)
            for name, n in (("train", 160), ("utility", 48), ("test", 128), ("support", 16), ("query", 128))
        }
        match, fresh = (torch.randn(128, D, generator=rng) for _ in range(2))
        for level, labels, parts, links in teacher(frames, seen, seed):
            x, y = (value[list(seen)].flatten(0, 1) for value in (frames["train"], labels["train"]))
            for init in ("small", "random"):
                for arm in ARMS:
                    student = FactorStudent(arm, seed, init)
                    opt = torch.optim.AdamW(student.parameters(), lr=.008, weight_decay=0)
                    sampling = torch.Generator().manual_seed(seed + 923)
                    for step in range(240):
                        batch = torch.randint(len(x), (96,), generator=sampling)
                        loss = F.mse_loss(student(x[batch]), y[batch])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        if step + 1 in (80, 160) and arm in ("static", "evolving"):
                            propose(student, frames["utility"], labels["utility"], seen,
                                    1 if step == 79 else 2, arm == "evolving")
                    item = {
                        "seed": seed, "shift": shift, "share": level, "arm": arm, "init": init,
                        "bytes": physical(student),
                        "seen_mse": losses(student, frames["test"], labels["test"], seen).mean().item(),
                        "query_mse": losses(student, frames["query"], labels["query"], unseen).mean().item(),
                        "support_query_mse": {},
                        "intervention": {},
                        "function_match": {},
                    }
                    if arm in ("evolving", "static"):
                        item["support_query_mse"] = {
                            str(count): value for count, value in transfer(student, frames, labels, seen, unseen).items()
                        }
                        if level:
                            diag = diagnostic(student, parts, links, frames, labels, match, fresh, seen, unseen)
                            item["intervention"] = {
                                name: value for name, value in diag.items() if type(value) in (float, int, bool)
                            }
                            item["function_match"] = {
                                name: value for name, value in diag["extraction"].items()
                                if type(value) in (float, int, bool)
                            }
                    records.append(item)
    return records


def verify(actual, reference, tolerance):
    def key(row):
        return tuple(row[name] for name in ("seed", "shift", "share", "arm", "init"))

    def index(rows):
        result = {key(row): row for row in rows}
        if len(rows) != len(result):
            raise ValueError("duplicate result case")
        return result

    left, right = index(actual), index(reference)
    if len(left) != 72 or left.keys() != right.keys():
        raise ValueError("expected the same 72 cases")
    errors = []
    for case, row in left.items():
        expected = right[case]
        if row["bytes"] != expected["bytes"]:
            raise ValueError(f"serialized size mismatch at {case}")
        values = [(name, row[name], expected[name]) for name in ("seen_mse", "query_mse")]
        for section in ("support_query_mse", "intervention", "function_match"):
            if row[section].keys() != expected[section].keys():
                raise ValueError(f"metrics differ at {case}, {section}")
            values.extend((f"{section}.{name}", value, expected[section][name])
                          for name, value in row[section].items())
        for name, actual_value, reference_value in values:
            if not math.isfinite(actual_value) or not math.isfinite(reference_value):
                raise ValueError(f"non-finite metric at {case}, {name}")
            errors.append((abs(actual_value - reference_value), case, name))
    maximum, case, name = max(errors)
    if maximum > tolerance:
        raise SystemExit(f"maximum difference {maximum:.6g} at {case}, {name}, exceeds {tolerance:g}")
    print(f"Verified 72 cases and {len(errors)} metrics. Maximum absolute difference {maximum:.6g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write a JSON receipt for this run")
    parser.add_argument("--no-verify", action="store_true", help="skip comparison to the Live I receipt")
    parser.add_argument("--atol", type=float, default=1e-4, help="absolute metric tolerance for verification")
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative")
    if sys.byteorder != "little":
        raise SystemExit("the recorded overlay format uses little endian")
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = run()
    if args.output is not None:
        receipt = {"torch": torch.__version__, "threads": 1, "active_s": time.perf_counter()-started, "records": records}
        args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not args.no_verify:
        reference = json.loads(Path(__file__).with_name("reference.json").read_text(encoding="utf-8"))
        verify(records, reference["records"], args.atol)
    print(f"CPU replay finished in {time.perf_counter()-started:.1f} s.")


if __name__ == "__main__":
    main()
