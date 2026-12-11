"""CPU-only Level I checkpoint diagnostics for update transfer and core interventions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from torch.func import functional_call
from torch.nn.functional import mse_loss

from nsgraph.experiment import _load_frozen
from nsgraph.level1 import build
from nsgraph.level1_data import ModelEpisode
from nsgraph.run_artifacts import digest, utc_now
from nsgraph.run_protocol import MIN_QUERY, PRIMARY_SUPPORT, TARGET_VARIANCE_FLOOR
from nsgraph.training import adapt_boundary


STEPS = 5
NORMS = (0.001, 0.01, 0.1)
RULES = ("closest", "second")
VARIANTS = ("coherent_open", "untied")
PROTOCOL = 2


def stable_seed(*parts):
    data = json.dumps(parts, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def write_once(path, data):
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def load_run(run_dir, splits, freeze=None, revision=None):
    config = json.loads((run_dir / "config.json").read_text())
    if config["variant"] not in VARIANTS:
        raise ValueError("Diagnostics require coherent_open or untied Level I checkpoints")
    checkpoint = run_dir / "best.pt"
    if freeze is not None:
        frozen = _load_frozen(argparse.Namespace(freeze=freeze, revision=revision), config, splits)
        if checkpoint.resolve() != frozen.resolve():
            raise ValueError("Run directory does not match the main freeze")
    torch.manual_seed(config["seed"])
    experiment = build(config, splits, torch.device("cpu"), allow_test=freeze is not None)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    run_meta = json.loads((run_dir / "run.json").read_text())
    if (run_meta["split_sha256"], run_meta["config_sha256"], run_meta["best_step"]) != (
        digest(splits), digest(run_dir / "config.json"), state["step"],
    ):
        raise ValueError("Checkpoint step, configuration, or splits disagree with run metadata")
    experiment.load_state_dict(state["experiment"])
    experiment.model.eval()
    return experiment, {"variant": config["variant"], "seed": config["seed"],
                        "checkpoint_sha256": digest(checkpoint), "step": state["step"]}


def get_episode(experiment, split, program, graph):
    data = experiment.data
    if split == "test" and not experiment.allow_test:
        raise ValueError("Test access requires the main freeze")
    if program not in data.manifest.program_ids(split):
        raise ValueError("Program is outside the requested split")
    graph_split = {"train": "known", "validation": "validation", "test": "new"}[split]
    if graph not in data.graph_splits[graph_split]:
        raise ValueError("Graph is outside the requested split")
    # Use the runner's paired evaluation stream, including the inputs that
    # the standard adapter omits when it discards calibration predictions.
    raw = data.evaluation_data.sample_episode(
        cell="train" if split == "train" else "new_program_new_placement",
        task_id=program, placement_id=graph, support_size=PRIMARY_SUPPORT, index=0,
    )
    support_x, support_y, query_x, query_y, cal_x, cal_y = map(
        torch.from_numpy,
        (raw.support_x, raw.support_y, raw.query_x, raw.query_y,
         raw.calibration_x, raw.calibration_y),
    )
    if len(query_x) < MIN_QUERY:
        raise ValueError("Query count below the Level I minimum")
    variance = cal_y.double().var(dim=0, correction=0).mean().item()
    raw_episode = ModelEpisode(
        program, graph, "0", raw.cell, data.placements[graph],
        support_x, support_y, query_x, query_y, cal_y,
    )
    # The stabilized runner fits a scale on support labels only. Older
    # checkpoints used unit scale and expose only the preparation method.
    scale = experiment._target_scale(raw_episode) if hasattr(experiment, "_target_scale") else 1.0
    if experiment.config.get("support_target_scaling") and not hasattr(experiment, "_target_scale"):
        raise ValueError("A support-scaled checkpoint needs the stabilized Level I adapter")
    return (experiment._training_episode(raw_episode), cal_x,
            max(variance, TARGET_VARIANCE_FLOOR), scale)


def slots(placement, bank):
    return tuple(index for index, occurrence in enumerate(placement.occurrences)
                 if occurrence.type_id == bank)


def roles(placement, bank):
    bank_slots = slots(placement, bank)
    outgoing = Counter(node for sources in placement.incoming.values() for node in sources)
    return Counter(
        (phase, len(placement.incoming.get((slot, phase), ())),
         outgoing[slot, phase], (slot, phase) in placement.readouts)
        for slot in bank_slots for phase in range(3)
    )


def distance(left, right):
    return sum((left - right).values()) + sum((right - left).values())


def pairings(data, target_program, target_graph, bank):
    target = roles(data.placements[target_graph], bank)
    graphs = sorted(
        (name for name in data.graph_splits["known"] if slots(data.placements[name], bank)),
        key=lambda name: (distance(target, roles(data.placements[name], bank)), name),
    )
    if len(graphs) < 2:
        raise ValueError("Pairing requires at least two eligible training placements")
    rng = random.Random(stable_seed("pair", target_program, target_graph, bank))
    program = rng.choice(data.manifest.program_ids("train"))
    return program, {"closest": graphs[0], "second": graphs[1],
                     "random_pair": rng.choice(graphs)}


class WithParameters(nn.Module):
    """Run the same model with an ephemeral, strictly targeted override."""

    def __init__(self, model, overrides, port_nodes=()):
        super().__init__()
        self.model = model
        self.overrides = overrides
        self.port_nodes = port_nodes

    def initial_boundary(self, placement):
        return self.model.initial_boundary(placement)

    def forward(self, x, placement, boundary):
        if self.port_nodes:
            boundary = dict(boundary)
            for node in self.port_nodes:
                name = self.model._key("V", node)
                if name in boundary:
                    boundary[name] = boundary[name].roll(1, dims=0)
        return functional_call(self.model, self.overrides, (x, placement, boundary))


def adapt(model, episode, lr):
    boundary = adapt_boundary(model, episode, steps=STEPS, lr=lr, mode="first_order")
    return {name: value.detach() for name, value in boundary.items()}


def gradient(model, episode, boundary, names, query=False):
    parameters = dict(model.named_parameters())
    x, y = (episode.query_x, episode.query_y) if query else (episode.support_x, episode.support_y)
    loss = mse_loss(model(x, episode.placement, boundary), y)
    return tuple(value.detach() for value in torch.autograd.grad(
        loss, [parameters[name] for name in names], materialize_grads=True,
    ))


def inner(left, right):
    return math.fsum(torch.sum(a.double() * b.double()).item()
                     for a, b in zip(left, right, strict=True))


def update(model, names, direction, length):
    norm = math.sqrt(inner(direction, direction))
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Selected direction must have a finite nonzero norm")
    params = dict(model.named_parameters())
    result = {name: params[name].detach() - value * (length / norm)
              for name, value in zip(names, direction, strict=True)}
    actual = tuple(value - params[name].detach() for name, value in result.items())
    actual_norm = math.sqrt(inner(actual, actual))
    if not math.isclose(actual_norm, length, rel_tol=0.002, abs_tol=1e-7):
        raise ValueError("Realized parameter step does not match its prescribed norm")
    return WithParameters(model, result), norm, actual_norm


@torch.no_grad()
def predictions(model, context, boundary, placement=None):
    episode, calibration_x, _, _ = context
    if placement is None:
        placement = episode.placement
    return (model(episode.query_x, placement, boundary),
            model(calibration_x, placement, boundary))


def effect(context, before, after):
    episode, _, variance, scale = context
    before_mse = mse_loss(before[0], episode.query_y).item() * scale**2
    after_mse = mse_loss(after[0], episode.query_y).item() * scale**2
    return {"before_mse": before_mse, "after_mse": after_mse,
            "variance": variance, "support_target_scale": scale, "normalized_delta": (after_mse - before_mse) / variance,
            "calibration_shift_rms": (after[1] - before[1]).square().mean().sqrt().item() * scale,
            "query_count": len(episode.query_x), "calibration_count": len(before[1])}


def transfer(experiment, target, graph, program, bank, rules, lengths, controls):
    model = experiment.model
    lr = experiment.config["inner_lr"]
    a_program, a_graphs = pairings(experiment.data, program, graph, bank)
    b_boundary = adapt(model, target[0], lr)
    b_before = predictions(model, target, b_boundary)
    for rule in rules:
        a_graph = a_graphs[rule]
        source = get_episode(experiment, "train", a_program, a_graph)
        a_boundary = adapt(model, source[0], lr)
        a_before = predictions(model, source, a_boundary)
        # Untied banks are indexed by occurrence, so use a single source
        # occurrence and record where that slot actually lands in B.
        bank_id = slots(source[0].placement, bank)[0] if experiment.config["variant"] == "untied" else bank
        names = model.core_parameter_names(bank_id)
        a_nodes = model.core_occurrences(source[0].placement, bank_id)
        b_nodes = model.core_occurrences(target[0].placement, bank_id)
        if not a_nodes or not b_nodes or any(not name.startswith(f"core.{bank_id}.") for name in names):
            raise ValueError("Invalid update target")
        direction = gradient(model, source[0], a_boundary, names)
        directions = {"support_gradient": direction}
        if controls and rule != "random_pair":
            rng = torch.Generator().manual_seed(stable_seed("direction", program, graph, bank))
            directions["random_direction"] = tuple(torch.randn(value.shape, generator=rng, dtype=value.dtype)
                                                    for value in direction)
        b_gradient = gradient(model, target[0], b_boundary, names, query=True)
        for name, vector in directions.items():
            for length in lengths:
                changed, grad_norm, realized = update(model, names, vector, length)
                a_after = predictions(changed, source, a_boundary)
                b_after = predictions(changed, target, b_boundary)
                yield {
                    "kind": "transfer", "pairing": rule, "direction": name, "bank": bank,
                    "actual_bank": bank_id, "norm": length, "actual_norm": realized,
                    "source_direction_norm": grad_norm,
                    "source_program": a_program, "source_graph": a_graph,
                    "source_nodes": a_nodes, "target_nodes": b_nodes,
                    "source_support_count": len(source[0].support_x),
                    "target_support_count": len(target[0].support_x),
                    "support_core_steps": 1, "boundary_steps": STEPS,
                    "query_linear_prediction": -length * inner(vector, b_gradient) * target[3]**2 / grad_norm,
                    "source": effect(source, a_before, a_after),
                    "target": effect(target, b_before, b_after),
                }


def interventions(experiment, context, bank, program, graph):
    model = experiment.model
    episode = context[0]
    placement = episode.placement
    lr = experiment.config["inner_lr"]
    names = model.core_parameter_names(bank)
    targets = model.core_occurrences(placement, bank)
    params = dict(model.named_parameters())
    rng = torch.Generator().manual_seed(stable_seed("core", experiment.config["seed"], bank))
    random_core = {
        name: torch.empty_like(params[name]).uniform_(
            -1 / math.sqrt(params[name].shape[1]), 1 / math.sqrt(params[name].shape[1]), generator=rng,
        ) if name.endswith(".weight") else torch.zeros_like(params[name]) for name in names
    }
    zero_transitions = {name: torch.zeros_like(params[name]) for name in names if name.endswith(".weight")}
    initial_boundary = model.initial_boundary(placement)
    port_nodes = tuple(node for node in targets if model._key("V", node) in initial_boundary)
    if not port_nodes or not zero_transitions:
        raise ValueError("Selected type must have active exports and internal transitions")
    alternate = max(
        (other for other in range(len(model.core)) if other != bank and len(slots(placement, other)) == len(slots(placement, bank))),
        key=lambda other: (distance(roles(placement, other), roles(placement, bank)), -other),
    )
    # Swap placement assignments globally. Port connectivity and bank multiplicities
    # are preserved when the types occur equally often in the graph.
    occurrences = tuple(
        replace(occurrence, type_id={bank: alternate, alternate: bank}.get(occurrence.type_id, occurrence.type_id))
        for occurrence in placement.occurrences
    )
    relocated = replace(placement, occurrences=occurrences)
    model.validate_placement(relocated)
    if model.core_occurrences(relocated, bank) != model.core_occurrences(placement, alternate):
        raise ValueError("Relocation did not exchange the selected sites")
    boundary = adapt(model, episode, lr)
    before = predictions(model, context, boundary)
    conditions = (
        ("random_core", WithParameters(model, random_core), placement),
        ("zero_transitions", WithParameters(model, zero_transitions), placement),
        ("permuted_export_ports", WithParameters(model, {}, port_nodes), placement),
        ("relocation_swap", model, relocated),
    )
    for condition, changed, graph_placement in conditions:
        new_episode = replace(episode, placement=graph_placement)
        recovered_boundary = adapt(changed, new_episode, lr)
        yield {
            "kind": "intervention", "intervention": condition, "bank": bank,
            "support_count": len(episode.support_x), "boundary_steps": STEPS,
            "target_nodes": targets, "permuted_nodes": port_nodes if condition == "permuted_export_ports" else (),
            "overrides": sorted(changed.overrides) if isinstance(changed, WithParameters) else [],
            "relocation_swap_bank": alternate if condition == "relocation_swap" else None,
            "target_nodes_after": model.core_occurrences(graph_placement, bank),
            "frozen_boundary": effect(context, before, predictions(changed, context, boundary, graph_placement)),
            "recovered": effect(context, before, predictions(changed, context, recovered_boundary, graph_placement)),
        }


def rows(experiment, identity, split, banks, rules, lengths, limit, controls):
    data = experiment.data
    graphs = data.graph_splits["validation" if split == "validation" else "new"]
    programs = data.manifest.program_ids(split)[:limit]
    for program, graph in itertools.product(programs, graphs):
        context = get_episode(experiment, split, program, graph)
        for bank in banks:
            metadata = dict(identity, split=split, program=program, graph=graph, episode_id=0)
            for row in transfer(experiment, context, graph, program, bank, rules, lengths, controls):
                yield dict(metadata, **row)
            if controls and identity["variant"] == "coherent_open":
                for row in interventions(experiment, context, bank, program, graph):
                    yield dict(metadata, **row)


def interval(values):
    """Bootstrap crossed seeds and programs, averaging fixed placements within each pair."""
    seeds = sorted({seed for seed, _ in values})
    programs = sorted({program for _, program in values})
    if len(seeds) < 2 or len(programs) < 2 or len(values) != len(seeds) * len(programs):
        return None
    grid = [[statistics.mean(values[seed, program]) for program in programs] for seed in seeds]
    rng = random.Random(416071)
    draws = []
    for _ in range(2000):
        sampled_seeds = rng.choices(range(len(seeds)), k=len(seeds))
        sampled_programs = rng.choices(range(len(programs)), k=len(programs))
        draws.append(statistics.mean(grid[seed][program]
                                    for seed in sampled_seeds for program in sampled_programs))
    draws.sort()
    return [draws[49], draws[1949]]


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        prefix = [row["variant"], row["kind"]]
        if row["kind"] == "transfer":
            group = (*prefix, row["pairing"], row["direction"])
            endpoints = ("source", "target")
        else:
            group = (*prefix, row["intervention"])
            endpoints = ("frozen_boundary", "recovered")
        for endpoint in endpoints:
            groups[(*group, endpoint)].append((row["seed"], row["program"], row[endpoint]))
    summaries = []
    for group, outcomes in sorted(groups.items()):
        deltas = [outcome["normalized_delta"] for _, _, outcome in outcomes]
        crossed = defaultdict(list)
        for seed, program, outcome in outcomes:
            crossed[seed, program].append(outcome["normalized_delta"])
        summaries.append({
            "condition": group, "count": len(deltas), "mean_delta": statistics.mean(deltas),
            "mean_delta_ci95": interval(crossed),
            "fraction_worse": sum(delta > 0 for delta in deltas) / len(deltas),
            "worst_delta": max(deltas),
            "p90_delta": sorted(deltas)[math.ceil(0.9 * len(deltas)) - 1],
            "mean_calibration_shift_rms": statistics.mean(
                outcome["calibration_shift_rms"] for _, _, outcome in outcomes
            ),
        })
    return summaries


def paired_contrasts(records, rule):
    """Compare target deltas on the same seed, target program and placement."""
    outcomes = defaultdict(dict)
    for row in records:
        if row["kind"] != "transfer":
            continue
        condition = row["variant"], row["pairing"], row["direction"]
        key = row["seed"], row["program"], row["graph"]
        outcomes[condition][key] = row["target"]["normalized_delta"]
    primary = outcomes["coherent_open", rule, "support_gradient"]
    controls = (
        ("coherent_open", "random_pair", "support_gradient"),
        ("coherent_open", rule, "random_direction"),
        ("untied", rule, "support_gradient"),
    )
    results = []
    for control in controls:
        other = outcomes[control]
        crossed = defaultdict(list)
        for key in sorted(primary.keys() & other.keys()):
            crossed[key[:2]].append(primary[key] - other[key])
        if crossed:
            deltas = list(itertools.chain.from_iterable(crossed.values()))
            results.append({"control": control, "matched_contexts": len(deltas),
                            "mean_delta_difference": statistics.mean(deltas),
                            "ci95": interval(crossed)})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "test"))
    parser.add_argument("--run-dir", type=Path, required=True, action="append")
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--main-freeze", type=Path)
    parser.add_argument("--revision")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    split_hash = digest(args.splits)
    records = []
    identities = set()
    if args.phase == "select":
        if args.main_freeze:
            parser.error("Selection takes validation checkpoints only")
        for path in args.run_dir:
            experiment, identity = load_run(path, args.splits)
            key = identity["variant"], identity["seed"]
            if key in identities:
                raise ValueError(f"Duplicate checkpoint {key}")
            identities.add(key)
            run_meta = json.loads((path / "run.json").read_text())
            if identity["variant"] != "coherent_open" or run_meta["phase"] != "validation" or run_meta["status"] != "complete":
                raise ValueError("Selection requires a completed coherent_open validation run")
            records.extend(rows(experiment, identity, "validation", range(len(experiment.model.core)),
                                RULES, NORMS, 12, False))
        scores = defaultdict(list)
        for row in records:
            # Absolute post-update normalized error on B. A's absolute error
            # and the zero-update baselines are retained in the raw records.
            key = row["bank"], row["pairing"], row["norm"]
            scores[key].append(row["target"]["after_mse"] / row["target"]["variance"])
        ranking = sorted((statistics.mean(values), key) for key, values in scores.items())
        score, (bank, rule, norm) = ranking[0]
        write_once(args.protocol, {
            "version": PROTOCOL, "splits_sha256": split_hash,
            "created_at": utc_now(), "implementation_sha256": digest(Path(__file__)),
            "bank": bank, "pairing": rule, "norm": norm, "validation_absolute_nmse": score,
            "ranking": ranking, "selection_checkpoints": sorted({row["checkpoint_sha256"] for row in records}),
            "test_program_limit": 16, "boundary_steps": STEPS,
        })
        selected_rows = []
        for path in args.run_dir:
            experiment, identity = load_run(path, args.splits)
            selected_rows.extend(rows(experiment, identity, "validation", (bank,), (rule, "random_pair"),
                                      (norm,), 12, True))
        with (args.output / "selected_controls.jsonl").open("x", encoding="utf-8") as output:
            for record in selected_rows:
                output.write(json.dumps(record, allow_nan=False) + "\n")
        summary = {"selection_score": score, "candidate_count": len(ranking),
                   "selected_control_rows": len(selected_rows),
                   "descriptive_selected_effects": summarize(selected_rows),
                   "descriptive_paired_contrasts": paired_contrasts(selected_rows, rule)}
    else:
        if not args.main_freeze:
            parser.error("Test requires the main freeze")
        protocol = json.loads(args.protocol.read_text())
        if (protocol["version"], protocol["splits_sha256"], protocol["boundary_steps"],
                protocol["implementation_sha256"]) != (PROTOCOL, split_hash, STEPS, digest(Path(__file__))):
            raise ValueError("Diagnostics protocol does not match the code and splits")
        for path in args.run_dir:
            experiment, identity = load_run(path, args.splits, args.main_freeze, args.revision)
            key = identity["variant"], identity["seed"]
            if key in identities:
                raise ValueError(f"Duplicate checkpoint {key}")
            identities.add(key)
            records.extend(rows(experiment, identity, "test", (protocol["bank"],),
                                (protocol["pairing"], "random_pair"), (protocol["norm"],),
                                protocol["test_program_limit"], True))
        summary = {"effects": summarize(records), "main_freeze_sha256": digest(args.main_freeze),
                   "paired_contrasts": paired_contrasts(records, protocol["pairing"])}
    with (args.output / "contexts.jsonl").open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, allow_nan=False) + "\n")
    write_once(args.output / "summary.json", dict(
        summary, rows=len(records), seconds=time.perf_counter() - started,
        device="cpu", threads=1, protocol_sha256=digest(args.protocol),
    ))


if __name__ == "__main__":
    main()
