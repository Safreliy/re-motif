"""Shared and private residual vector books for native Olala matrices."""
import math
from pathlib import Path

import torch
from torch.nn import functional as F


WIDTH = 4
K = 256
MATRIX_ROLES = ("up", "down")


def normalized(weight):
    value = weight.float()
    scale = value.square().mean(dim=-1).sqrt().clamp_min(2**-24).half()
    return (value / scale.float()[:, None]).reshape(-1, WIDTH), scale


def nearest(values, centers):
    norm = centers.square().sum(dim=-1)
    return torch.cat([(norm - 2 * chunk @ centers.T).argmin(dim=-1) for chunk in values.split(8192)])


def fit_book(values, seed, iterations):
    generator = torch.Generator(device=values.device).manual_seed(seed)
    centers = values[torch.randperm(len(values), device=values.device, generator=generator)[:K]]
    for _ in range(iterations):
        index = nearest(values, centers)
        sums = torch.zeros_like(centers).index_add_(0, index, values)
        count = torch.bincount(index, minlength=len(centers))[:, None]
        centers = torch.where(count > 0, sums / count.clamp_min(1), centers)
    return centers.half()


def sample(values, experts, stage, seed, samples):
    parts = []
    count = max(K, samples // len(experts))
    for expert in experts:
        array = values[expert]
        gen = torch.Generator(device=array.device).manual_seed(seed + expert * 1291 + stage * 71)
        rows = torch.randint(len(array), (count,), generator=gen, device=array.device)
        parts.append(array[rows])
    return torch.cat(parts)


def fit_rvq(weights, groups, private_late, mode, seed, iterations=10, samples=8192):
    """Fit each role separately. Late splitting preserves the first shared book."""
    books = {}
    matrices = {}
    experts = [expert for group in groups for expert in group]
    for role, weight in zip(MATRIX_ROLES, weights, strict=True):
        first_groups = [[e] for e in experts] if mode == "private" else groups
        for group_no, group in enumerate(first_groups):
            data, scales = {}, {}
            for expert in group:
                data[expert], scales[expert] = normalized(weight[expert])
            prefix = f"{role}/{group_no}"
            book0 = prefix + "/0"
            b0 = fit_book(sample(data, group, 0, seed, samples), seed, iterations)
            books[book0] = b0.cpu()
            first = {e: nearest(data[e], b0.float()) for e in group}
            residual = {e: data[e] - b0[first[e]].float() for e in group}
            second_groups = [group]
            if mode == "late":
                second_groups = [[e] for e in group if e in private_late]
                pooled = [e for e in group if e not in private_late]
                if pooled:
                    second_groups.append(pooled)
            for j, subset in enumerate(second_groups):
                book1 = f"{prefix}/1/{j}"
                b1 = fit_book(sample(residual, subset, 1, seed, samples), seed + 1, iterations)
                books[book1] = b1.cpu()
                for e in subset:
                    rows, cols = weight[e].shape
                    second = nearest(residual[e], b1.float())
                    gain = residual[e].square() - (residual[e] - b1[second].float()).square()
                    gain = gain.reshape(rows, -1).sum(dim=-1) * scales[e].float().square()
                    matrices[f"{e}/{role}"] = {
                        "shape": [rows, cols], "scale": scales[e].cpu(),
                        "indices": first[e].reshape(rows, -1).byte().cpu(),
                        "residual": second.reshape(rows, -1).byte().cpu(),
                        "gain": gain.cpu(), "books": [book0, book1],
                    }
    return {"mode": mode, "books": books, "matrices": matrices}


def pack_rows(codes, bits):
    if codes.shape[-1] % 8:
        raise ValueError("Scalar codes require multiples of eight per row")
    shifts = torch.arange(8, device=codes.device) * bits
    groups = (codes.long().reshape(*codes.shape[:-1], -1, 8) << shifts).sum(dim=-1)
    offsets = torch.arange(bits, device=codes.device) * 8
    return ((groups[..., None] >> offsets) & 255).flatten(-2).byte()


def unpack_rows(codes, bits):
    offsets = torch.arange(bits, device=codes.device) * 8
    groups = (codes.long().reshape(*codes.shape[:-1], -1, bits) << offsets).sum(dim=-1)
    shifts = torch.arange(8, device=codes.device) * bits
    return ((groups[..., None] >> shifts) & ((1 << bits) - 1)).flatten(-2)


def scalar(weight, bits, block=32):
    top = (1 << (bits - 1)) - 1
    values = weight.float().reshape(weight.shape[0], -1, block)
    scale = (values.abs().amax(dim=-1) / top).clamp_min(2**-24).half().float()
    error = torch.full_like(scale, math.inf)
    best = torch.zeros_like(values, dtype=torch.int16)
    best_scale = scale.clone()
    for _ in range(6):
        code = (values / scale[..., None]).round().clamp(-top - 1, top)
        current_error = (code * scale[..., None] - values).square().sum(dim=-1)
        good = current_error < error
        best[good] = code[good].short() + top + 1
        best_scale[good] = scale[good]
        error = torch.minimum(error, current_error)
        scale = ((code * values).sum(-1) / code.square().sum(-1).clamp_min(1)).clamp_min(2**-24)
        scale = scale.half().float()
    return {
        "shape": list(weight.shape), "scale": best_scale.half().cpu(),
        "indices": pack_rows(best.flatten(1), bits).cpu(), "bits": bits, "block": block,
    }


def fit_q4_rvq(weights, groups, mode, seed, iterations, samples):
    """Use a factored Q4 base and an eight-dimensional residual book on half the rows."""
    width = 8
    block = 32
    matrices = {}
    books = {}
    for role, weight in zip(MATRIX_ROLES, weights, strict=True):
        for number, group in enumerate(groups):
            residuals = {}
            for e in group:
                matrix = scalar(weight[e], 4, block=block)
                key = f"{e}/{role}"
                matrices[key] = matrix
                index = unpack_rows(matrix["indices"].to(weight.device), 4).float() - 8
                scale = matrix["scale"].to(weight.device).float().repeat_interleave(block, dim=-1)
                residuals[e] = (weight[e].float() / scale - index).reshape(-1, width)
            book_id = f"{role}/{number}/residual"
            book = fit_book(sample(residuals, group, 1, seed, samples), seed + 1, iterations)
            books[book_id] = book.cpu()
            for e in group:
                matrix = matrices[f"{e}/{role}"]
                rows, cols = matrix["shape"]
                residual = residuals[e]
                index = nearest(residual, book.float())
                gain = residual.square() - (residual - book[index].float()).square()
                block_gain = gain.reshape(rows, -1, block).sum(dim=-1)
                gain = (block_gain * matrix["scale"].to(gain.device).float().square()).sum(dim=-1)
                kept = torch.zeros(rows, dtype=torch.bool, device=gain.device)
                kept[gain.argsort(descending=True, stable=True)[:rows // 2]] = True
                matrix.update(residual_book=book_id, residual_width=width, residual_present=kept.cpu(),
                              residual=index.reshape(rows, cols // width)[kept].byte().cpu(), gain=gain.cpu())
    return {"mode": mode, "books": books, "matrices": matrices}


def tensor_bytes(value):
    if isinstance(value, torch.Tensor):
        return value.nbytes
    if isinstance(value, dict):
        return sum(map(tensor_bytes, value.values()))
    return 0


def save_rvq(payload, file, reference=None):
    """Match the physical shared file by dropping the lowest gain residual rows."""
    file = Path(file)
    matrices = payload["matrices"]
    gain_by_matrix = {key: matrix.pop("gain") for key, matrix in matrices.items()}
    original = {
        key: matrix.get("residual_present", torch.ones(len(matrix["scale"]), dtype=torch.bool))
        for key, matrix in matrices.items()
    }
    complete = {key: matrix["residual"] for key, matrix in matrices.items()}
    row_bytes = {key: values.shape[1] for key, values in complete.items()}
    priority = sorted(
        (float(gain_by_matrix[key][row]) / row_bytes[key], key, row)
        for key, mask in original.items() for row in torch.where(mask)[0].tolist()
    ) if reference is not None else []
    masks = {key: value.clone() for key, value in original.items()}
    for key, matrix in matrices.items():
        matrix["residual_present"] = masks[key]
    removed = 0
    partial = file.with_suffix(file.suffix + ".tmp")
    while True:
        torch.save(payload, partial)
        if reference is None or partial.stat().st_size <= reference:
            break
        need = partial.stat().st_size - reference
        affected = set()
        while need > 0 and removed < len(priority):
            _, key, row = priority[removed]
            masks[key][row] = False
            need -= row_bytes[key]
            affected.add(key)
            removed += 1
        if not affected:
            raise ValueError("Byte cap is smaller than the first stage and books")
        for key in affected:
            matrices[key]["residual"] = complete[key][masks[key][original[key]]]
    partial.replace(file)
    return {"artifact_bytes": file.stat().st_size, "tensor_bytes": tensor_bytes(payload),
            "residual_rows_dropped": removed}


class Runtime:
    def __init__(self, path, device, tile=64, layer=None):
        payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        self.mode = payload["mode"]
        self.tile = tile
        if "layer_expert_ids" in payload:
            if layer is None or layer not in payload["layer_expert_ids"]:
                raise ValueError("A multilayer patch requires one covered layer")
            self.layer = layer
            self.experts = payload["layer_expert_ids"][layer]
            self.consumer_index = {expert: layer * 256 + expert for expert in self.experts}
            keys = {f"{index}/{role}" for index in self.consumer_index.values() for role in MATRIX_ROLES}
            matrices = {key: payload["matrices"][key] for key in keys}
        else:
            self.layer = int(payload["layer"])
            self.experts = payload["expert_ids"]
            if layer is not None and layer != self.layer:
                raise ValueError("A single-layer patch cannot replace another layer")
            self.consumer_index = {expert: expert for expert in self.experts}
            matrices = payload["matrices"]
        used_books = set()
        for matrix in matrices.values():
            used_books.update(matrix.get("books", []))
            if "residual_book" in matrix:
                used_books.add(matrix["residual_book"])
        all_books = payload.get("books", {})
        books = {key: all_books[key] for key in used_books}
        self.bytes = tensor_bytes(matrices) + tensor_bytes(books)
        self.books = {key: value.to(device) for key, value in books.items()}
        self.matrices = {}
        self.book_consumers = {book: [] for book in self.books}
        self.residual_offset = {}
        for key, matrix in matrices.items():
            self.matrices[key] = {name: value.to(device) if isinstance(value, torch.Tensor) else value
                                  for name, value in matrix.items()}
            for book in matrix.get("books", []):
                self.book_consumers[book].append(key)
            if "residual_book" in matrix:
                self.book_consumers[matrix["residual_book"]].append(key)
            if "residual_present" in matrix:
                self.residual_offset[key] = torch.cat(
                    (torch.zeros(1, dtype=torch.long), matrix["residual_present"].long().cumsum(0))
                ).tolist()

    def _apply_residual(self, key, values, start, end, book):
        matrix = self.matrices[key]
        offset = self.residual_offset[key]
        left, right = offset[start], offset[end]
        if right == left:
            return values
        remainder = book[matrix["residual"][left:right].long()].float().reshape(right - left, -1)
        if right - left == end - start:
            return values + remainder
        values[matrix["residual_present"][start:end]] += remainder
        return values

    def decode_rows(self, key, start, end, dtype):
        matrix = self.matrices[key]
        scale = matrix["scale"][start:end].float()
        indices = matrix["indices"][start:end]
        if "bits" in matrix:
            bits = matrix["bits"]
            values = unpack_rows(indices, bits).float() - (1 << (bits - 1))
            if "residual_book" in matrix:
                values = self._apply_residual(key, values, start, end, self.books[matrix["residual_book"]])
            return (values.view(end - start, -1, matrix["block"]) * scale[..., None]).flatten(1).to(dtype)
        book0, book1 = (self.books[name] for name in matrix["books"])
        values = book0[indices.long()].float().flatten(1)
        values = self._apply_residual(key, values, start, end, book1)
        return (values * scale[:, None]).to(dtype)

    def linear(self, x, expert, role, tiled=True):
        key = f"{self.consumer_index[expert]}/{role}"
        rows, _ = self.matrices[key]["shape"]
        tile = self.tile if tiled else rows
        return torch.cat([F.linear(x, self.decode_rows(key, start, min(start + tile, rows), x.dtype))
                          for start in range(0, rows, tile)], dim=-1)

    def forward(self, x, expert, tiled=True):
        hidden = self.linear(x, expert, "up", tiled).relu().square()
        return self.linear(hidden, expert, "down", tiled)


def overlay(path, spec, device):
    runtime = Runtime(path, device, layer=spec["layer"])
    if runtime.layer != spec["layer"] or runtime.experts != spec["expert_ids"]:
        raise ValueError("Recipe and codec disagree on Olala consumers")
    return runtime.forward, {"codec_tensor_bytes": runtime.bytes, "mode": runtime.mode,
                             "decode_tile_rows": runtime.tile}
