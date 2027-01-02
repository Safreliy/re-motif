"""WT-only geometric address optimizer for the S20 byte canary."""

import math
from time import monotonic

import torch

from a_base import DEPTH, DIM, WIDTH, tensor_sha
from c_geometry import decode_bins, encode_bins, projection, rms

MOVES = ((0, 1), (0, -1), (1, 1), (1, -1))


def safe_fraction(n, d):
    return n / d if d else None


def scale_request(ema, initial):
    return min(4., max(.25, 2. ** round(.5 * math.log2(ema / initial))))


def clip_cells(adaptive, unit, scale):
    cap = .45 * unit
    scaled = adaptive * scale
    return scaled.clamp(-cap, cap), scaled.abs() > cap


def norm_limit(value, cap):
    return value * (cap / value.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-15)).clamp_max(1)


def decode_points(ids, book, maps):
    tiles = torch.arange(len(ids))[:, None]
    high, low = ids.long().unbind(1)
    vec = book[tiles, 0, high] + book[tiles, 1, low]
    return vec[..., :1] * maps[:, None, 0] + vec[..., 1:] * maps[:, None, 1]


def local_move(xy, start, book, maps, axis, sign):
    candidate = xy.clone()
    candidate[..., axis] += sign
    valid = (candidate[..., axis] >= 0) & (candidate[..., axis] <= 15)
    delta = decode_points(encode_bins(candidate.clamp_(0, 15)), book, maps) - start
    return candidate, delta, valid


def neighbors_rms2(ids, book, maps, move):
    _, delta, valid = local_move(decode_bins(ids), decode_points(ids, book, maps),
                                 book, maps, *move)
    distance = delta.square().sum(-1)
    return max(float(distance[valid].mean()), 1e-12) if valid.any() else 1e-12


def choose_move(ids, book, maps, residual, max_changes):
    xy = decode_bins(ids)
    start = decode_points(ids, book, maps)
    gain_best = torch.zeros_like(start[..., 0])
    chosen = xy.clone()
    delta_best = torch.zeros_like(start)
    for axis, sign in MOVES:
        candidate, delta, valid = local_move(xy, start, book, maps, axis, sign)
        gain = (2 * residual * delta - delta.square()).sum(-1)
        take = valid & (gain > gain_best)
        gain_best = torch.where(take, gain, gain_best)
        chosen = torch.where(take[..., None], candidate, chosen)
        delta_best = torch.where(take[..., None], delta, delta_best)
    take = gain_best > 0
    useful = int(take.sum())
    nonzero = int(residual.ne(0).any(-1).sum())
    assert useful <= nonzero
    if useful > max_changes:
        # Stable sorting also fixes budget ties across different tiles and slots.
        ranked = torch.argsort(gain_best.flatten(), descending=True, stable=True)[:max_changes]
        take.zero_()
        take.flatten()[ranked] = True
    chosen = torch.where(take[..., None], chosen, xy)
    delta_best = torch.where(take[..., None], delta_best, 0)
    moved = min(useful, max_changes)
    return chosen, delta_best, take, dict(slots=take.numel(), nonzero=nonzero, positive=useful,
                                         stay_nonzero=nonzero - useful, blocked=useful - moved, moved=moved)


def transport_units(coord, unit, moments, ratio):
    if ratio not in (0.0625, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16):
        raise ValueError("Unit transport must use a power of two")
    coord.mul_(ratio)
    unit.mul_(ratio)
    if moments:
        moments["exp_avg"].div_(ratio)
        moments["exp_avg_sq"].div_(ratio * ratio)


def transport_drift(residual, moments, drift, cell):
    residual.sub_(norm_limit(.25 * drift, .25 * cell))
    norm = drift.square().sum(-1, keepdim=True).sqrt()
    keep = (1 + (norm / cell).clamp_max(1 / 3)).reciprocal()
    moments["exp_avg"].mul_(keep)
    moments["exp_avg_sq"].mul_(keep.square())


class Geo:
    def __init__(self, bank, mode):
        if mode not in ("geo_h1", "geo_h2", "geo_h12", "geo_all"):
            raise ValueError(mode)
        self.bank = bank
        self.h1 = mode in ("geo_h1", "geo_h12", "geo_all")
        self.h2 = mode != "geo_h1"
        self.h3 = mode == "geo_all"
        self.drive = None
        self.residual = None
        self.cells2 = None
        self.proto_scale = [1., 1.]
        self.switches = [0, 0]
        self.moves = 0
        self.decisions = {k: 0 for k in ("solver_calls", "slots", "nonzero", "positive", "stay_nonzero", "blocked", "moved")}
        self.clip = [dict(elements=0, clipped=0, adaptive_sq=0., effective_sq=0.) for _ in range(2)]
        self.drive_clip = dict(elements=0, clipped=0, raw_cells_sq=0., scaled_cells_sq=0., applied_cells_sq=0.)
        self.budget_hits = 0
        self.update_probes = []
        self.own_seconds = 0.
        self.max_drift_rms = 0.
        self.accumulated_drift2 = 0.
        if self.h2:
            slots = (DEPTH * WIDTH // 4, 2 * DIM, 2)
            self.drive = torch.nn.Parameter(torch.zeros(slots))
            self.residual = torch.zeros_like(self.drive)
            # Down coord and decoded drive are mutually exclusive estimators.
            def mask(grad):
                grad = grad.clone()
                grad[:, 1].zero_()
                return grad
            bank.coord.register_hook(mask)
        with torch.no_grad():
            ids = bank(export=True)[0]
            self.initial_cells2 = [self.cell_probe(ids, d, MOVES[0]) for d in range(2)]
        self.cells2 = list(self.initial_cells2)

    def cell_probe(self, ids, direction, move):
        return neighbors_rms2(projection(ids, direction), projection(self.bank.book, direction),
                              projection(self.bank.maps, direction), move)

    def prepare(self, weights):
        start = monotonic()
        with torch.no_grad():
            if self.h2:
                self.down_before = self.bank.coord[:, 1].detach().clone()
            if self.h1:
                self.before_coords = self.bank.coord.detach().clone()
            if self.h3:
                ids = projection(self.bank(export=True)[0], 1)
                self.before_point = decode_points(ids, projection(self.bank.book, 1),
                                                  projection(self.bank.maps, 1))
        if self.h2:
            shape = weights[:, 1].shape
            surrogate = (self.drive - self.drive.detach()).reshape(shape)
            weights = torch.stack((weights[:, 0], weights[:, 1] + surrogate), 1)
        self.own_seconds += monotonic() - start
        return weights

    def reset(self):
        # Reset Adam and residual on the S20 boundary, retaining trained addresses,
        # unit labels, and their EMA observation history.
        if self.residual is not None:
            self.residual.zero_()

    def adapt_coord(self, adam):
        opt = adam.param_groups[0]
        lr, wd = opt["lr"], opt["weight_decay"]
        units = self.bank.unit.reshape(DEPTH, 2, WIDTH // 4, 1, 1)
        coords = self.bank.coord
        for direction in range(1 if self.h2 else 2):
            current = coords[:, direction]
            decay_only = self.before_coords[:, direction] * (1 - lr * wd)
            unit = units[:, direction]
            delta = (current - decay_only).view_as(unit.expand(-1, -1, 2 * DIM, 2))
            actual, clipped = clip_cells(delta, unit, self.proto_scale[direction])
            stat = self.clip[direction]
            stat["elements"] += clipped.numel()
            stat["clipped"] += int(clipped.sum())
            stat["adaptive_sq"] += float((delta / unit).square().sum())
            stat["effective_sq"] += float((actual / unit).square().sum())
            current.copy_(decay_only + actual.reshape_as(current))

    def refresh_scale(self, adam, step):
        ids = self.bank(export=True)[0]
        units = self.bank.unit.reshape(DEPTH, 2, WIDTH // 4, 1, 1)
        state = adam.state[self.bank.coord]
        for d in range(2):
            measured = self.cell_probe(ids, d, MOVES[(step // 16 - 1) % 4])
            self.cells2[d] = .95 * self.cells2[d] + .05 * measured
            wanted = scale_request(self.cells2[d], self.initial_cells2[d])
            ratio = wanted / self.proto_scale[d]
            if ratio != 1.:
                mom = {"exp_avg": state["exp_avg"][:, d], "exp_avg_sq": state["exp_avg_sq"][:, d]}
                transport_units(self.bank.coord[:, d], units[:, d], mom, ratio)
                assert torch.equal(self.bank(export=True)[0], ids), "Unit transport changed decoded IDs"
                self.switches[d] += 1
                self.proto_scale[d] = wanted

    @torch.no_grad()
    def after_step(self, adam, step):
        start = monotonic()
        if self.h2:
            self.bank.coord[:, 1].copy_(self.down_before)
        if self.h1:
            self.adapt_coord(adam)
            if step % 16 == 0:
                self.refresh_scale(adam, step)
        if self.h2:
            if not self.h1 and step % 16 == 0:
                ids = self.bank(export=True)[0]
                measured = self.cell_probe(ids, 1, MOVES[(step // 16 - 1) % 4])
                self.cells2[1] = .95 * self.cells2[1] + .05 * measured
            cell = math.sqrt(self.cells2[1])
            if self.h1:
                scaled = self.drive * self.proto_scale[1]
                threshold = .45 * cell
                applied = norm_limit(scaled, threshold)
                self.drive_clip["elements"] += scaled.shape[0] * scaled.shape[1]
                self.drive_clip["clipped"] += int((scaled.square().sum(-1) > threshold ** 2).sum())
                for tag, values in (("raw", self.drive), ("scaled", scaled), ("applied", applied)):
                    self.drive_clip[f"{tag}_cells_sq"] += float(values.square().sum()) / self.cells2[1]
                self.residual.add_(applied)
            else:
                self.drive_clip["elements"] += self.drive.shape[0] * self.drive.shape[1]
                before = float(self.drive.square().sum()) / self.cells2[1]
                for tag in ("raw", "scaled", "applied"):
                    self.drive_clip[f"{tag}_cells_sq"] += before
                self.residual.add_(self.drive)
            self.drive.zero_()
            if self.h3 or step % 4 == 0:
                ids = projection(self.bank(export=True)[0], 1)
                book = projection(self.bank.book, 1)
                maps = projection(self.bank.maps, 1)
                if self.h3:
                    drift = decode_points(ids, book, maps) - self.before_point
                    transport_drift(self.residual, adam.state[self.drive], drift, cell)
                    drift_rms = float(drift.square().mean().sqrt())
                    self.max_drift_rms = max(self.max_drift_rms, drift_rms)
                    self.accumulated_drift2 += drift_rms ** 2
                if step % 4 == 0:
                    cap = self.residual.shape[0] * self.residual.shape[1] // 32
                    xy, movement, take, stats = choose_move(ids, book, maps, self.residual, cap)
                    self.decisions["solver_calls"] += 1
                    for key, val in stats.items():
                        self.decisions[key] += val
                    original = self.bank.coord[:, 1].reshape(-1, 2 * DIM, 2)
                    rounded = (xy - 7.5) * projection(self.bank.unit, 1)
                    coords = torch.where(take[..., None], rounded, original)
                    self.bank.coord[:, 1].copy_(coords.reshape_as(self.bank.coord[:, 1]))
                    self.residual.sub_(movement)
                    switches = int(take.sum())
                    self.moves += switches
                    self.budget_hits += stats["blocked"] > 0
                    assert switches == stats["moved"]
            self.residual.copy_(norm_limit(self.residual, 2 * cell))
        if step < 3 or step % 256 == 0:
            self.update_probes.append(dict(step=step, coordinate_scales=list(self.proto_scale),
                                          cell_rms=[math.sqrt(x) for x in self.cells2], moves=self.moves,
                                          residual_rms=None if self.residual is None else rms(self.residual)))
        self.own_seconds += monotonic() - start

    def receipt(self, adam):
        state = adam.state.get(self.drive, {})
        values = list(state.values())
        d = self.decisions
        rates = dict(stay_given_nonzero=safe_fraction(d["stay_nonzero"], d["nonzero"]),
                     blocked_given_nonzero=safe_fraction(d["blocked"], d["nonzero"]),
                     blocked_given_positive=safe_fraction(d["blocked"], d["positive"]),
                     moved_given_nonzero=safe_fraction(d["moved"], d["nonzero"]),
                     cap_hit_rate=safe_fraction(self.budget_hits, d["solver_calls"]))
        clip = [dict(row, fraction=safe_fraction(row["clipped"], row["elements"]),
                     adam_rms_cells=math.sqrt(safe_fraction(row["adaptive_sq"], row["elements"]) or 0),
                     fulfilled_rms_cells=math.sqrt(safe_fraction(row["effective_sq"], row["elements"]) or 0))
                for row in self.clip]
        drive = dict(self.drive_clip, clipping_enabled=self.h1 and self.h2, fraction=safe_fraction(
            self.drive_clip["clipped"], self.drive_clip["elements"]) if self.h1 and self.h2 else None)
        for tag in ("raw", "scaled", "applied"):
            drive[f"{tag}_rms_cells"] = math.sqrt(safe_fraction(
                drive[f"{tag}_cells_sq"], drive["elements"]) or 0)
        return dict(enabled=[self.h1, self.h2, self.h3], unit_changes=list(self.switches),
                    decisions=dict(d), decision_rates=rates, coordinate_clips=clip,
                    decoded_drive_clips=drive,
                    cumulative_slot_moves=self.moves, active_churn_caps=self.budget_hits,
                    residual_bytes=0 if self.residual is None else self.residual.numel() * self.residual.element_size(),
                    optimizer_state_bytes=sum(v.numel() * v.element_size() for v in values),
                    optimizer_state_sha256=tensor_sha(values),
                    max_drift_rms=self.max_drift_rms, cumulative_mean_square_drift=self.accumulated_drift2,
                    probe_rows=list(self.update_probes), own_seconds=self.own_seconds)


@torch.no_grad()
def self_test():
    ids = encode_bins(torch.tensor([[[0, 0], [7, 7], [15, 15]]]))
    n = torch.arange(16)
    points = torch.stack((n % 4, n // 4), -1).float()
    maps = torch.eye(2).unsqueeze(0)
    book = torch.stack((4 * points, points), 0).unsqueeze(0)
    zero = torch.zeros(1, 3, 2)
    stay, delta, changed, stats = choose_move(ids, book, maps, zero, 3)
    assert stats == dict(slots=3, nonzero=0, positive=0, stay_nonzero=0, blocked=0, moved=0)
    assert torch.equal(stay, decode_bins(ids)) and not bool(delta.any()) and not bool(changed.any())
    edge_r = torch.tensor([[[-3., -4.], [0., 0.], [3., 4.]]])
    assert not bool(choose_move(ids, book, maps, edge_r, 3)[2].any())
    tie = torch.tensor([[[.5, 0], [0., 0.], [0., 0.]]])
    assert not bool(choose_move(ids, book, maps, tie, 3)[2].any())
    reversed_book = book.clone()
    reversed_book[0, 1, 1, 0] = -1.
    chosen, moved, mask, _ = choose_move(ids, reversed_book, maps,
                                      torch.tensor([[[-1., 0.], [0., 0.], [0., 0.]]]), 3)
    assert bool(mask[0, 0]) and chosen[0, 0].tolist() == [1, 0] and moved[0, 0].tolist() == [-1., 0.]
    coords = torch.tensor([[.126, -.437, .352]])
    unit = torch.tensor([[.04]])
    m = torch.ones_like(coords)
    v = 2 * m
    old_bin = (coords / unit + 8).clamp(0, 15).long()
    old_ratio = coords / unit
    transport_units(coords, unit, dict(exp_avg=m, exp_avg_sq=v), .5)
    assert torch.equal(old_bin, (coords / unit + 8).clamp(0, 15).long())
    assert torch.equal(old_ratio, coords / unit) and (m == 2).all() and (v == 8).all()
    both = torch.tensor([[[2., 1.], [2., 1.], [-2., -1.]]])
    _, _, mask, counts = choose_move(ids, book, maps, both, 1)
    assert int(mask.sum()) == 1 and counts == dict(slots=3, nonzero=3, positive=3, stay_nonzero=0, blocked=2, moved=1)
    synthetic_scales = []
    base_length = neighbors_rms2(ids, book, maps, MOVES[0])
    for stretch in (.5, 2.):
        measured = neighbors_rms2(ids, book * stretch, maps, MOVES[0])
        scale = scale_request(measured, base_length)
        assert scale == stretch
        adam = torch.tensor([.1, .8])
        unit = torch.tensor(1.)
        transport_unit = unit * scale
        transported_adam = adam * scale
        assert torch.equal(adam / unit, transported_adam / transport_unit)
        stepped, active = clip_cells(adam, transport_unit, scale)
        synthetic_scales.append(dict(distance_ratio=math.sqrt(measured / base_length), unit_scale=scale,
                                     baseline_at_same_distance_cells=(adam / transport_unit).tolist(),
                                     adaptive_before_clip_cells=(transported_adam / transport_unit).tolist(),
                                     adaptive_after_clip_cells=(stepped / transport_unit).tolist(),
                                     clip_mask=active.tolist()))
        assert torch.equal(active, torch.tensor([False, True]))
        assert torch.allclose(stepped / transport_unit, torch.tensor([.1, .45]))
    with torch.enable_grad():
        basis = book.clone().requires_grad_(True)
        out_before = decode_points(ids, basis, maps)
        out_before.sum().backward()
        assert basis.grad is not None and (basis.grad != 0).any()
    assert torch.equal(book, basis)
    out_after = decode_points(ids, basis - .01 * basis.grad, maps)
    assert not torch.equal(out_before, out_after)
    rem = torch.zeros_like(zero)
    m, v = torch.ones_like(rem), torch.ones_like(rem)
    transport_drift(rem, dict(exp_avg=m, exp_avg_sq=v), out_after - out_before, 1.)
    assert bool((rem != 0).any()) and bool((m < 1).all()) and torch.allclose(v, m.square())
    m0, v0, r0 = m.clone(), v.clone(), rem.clone()
    transport_drift(rem, dict(exp_avg=m, exp_avg_sq=v), zero, 1.)
    assert torch.equal(m0, m) and torch.equal(v0, v) and torch.equal(r0, rem)
    return dict(zero_and_tie_stay=True, boundaries=True, reversed_neighbor=True, deterministic_churn_cap=True,
                unit_transport_exact=True, real_bank_gradient=True, drift_transport=True,
                synthetic_neighbor_scale=synthetic_scales)
