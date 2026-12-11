"""Compare motif bank sizes and controls on the same synthetic regression split."""

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from nsgraph.data.scaling import RegressionDataset
from nsgraph.model import ModelConfig, SubgraphLibrary
from nsgraph.scale_placement import make_scale_placement


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


class TaskMLP(nn.Module):
    def __init__(self, input_width, target_parameters):
        super().__init__()
        # Two equal hidden widths, all affine biases included in the budget.
        cost = lambda width: width**2 + (input_width + 3) * width + 1
        width = 1
        while cost(width + 1) <= target_parameters:
            width += 1
        if abs(cost(width + 1) - target_parameters) < abs(cost(width) - target_parameters):
            width += 1
        self.layers = nn.Sequential(
            nn.Linear(input_width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1),
        )

    def forward(self, x, _route):
        return self.layers(x)


def task_input(x, task, indicators):
    return torch.cat((x, indicators[task].expand(len(x), -1)), dim=-1)


def evaluate(model, routes, indicators, dataset, batch_size, device):
    errors = {}
    with torch.no_grad():
        for batch in dataset.iter_batches("eval", batch_size):
            x, y = batch.x.to(device), batch.y.to(device)
            task = batch.task_id
            sse = F.mse_loss(model(task_input(x, task, indicators), routes[task]),
                             y, reduction="sum").item()
            task_sse, task_rows = errors.get(task, (0.0, 0))
            errors[task] = (task_sse + sse, task_rows + len(x))
    rows = sum(count for _, count in errors.values())
    return {"mse": sum(sse for sse, _ in errors.values()) / rows,
            "rows": rows, "by_task_sse_and_rows": errors}


def bank_gradient_norms(core):
    norms = []
    for bank_id, bank in enumerate(core):
        squared = []
        for name, parameter in bank.named_parameters():
            if parameter.grad is None:
                raise RuntimeError(f"missing gradient for bank {bank_id} parameter {name}")
            squared.append(parameter.grad.detach().double().square().sum())
        norms.append(torch.stack(squared).sum().sqrt())
    norms = torch.stack(norms)
    if not torch.isfinite(norms).all().item():
        raise RuntimeError("nonfinite motif bank gradient")
    return norms.tolist()


def bank_weight_changes(core, initial):
    norms = []
    for bank, original in zip(core, initial, strict=True):
        squared = [
            (parameter.detach().double() - before.to(device=parameter.device, dtype=torch.float64)).square().sum()
            for parameter, before in zip(bank.parameters(), original, strict=True)
        ]
        norms.append(torch.stack(squared).sum().sqrt())
    norms = torch.stack(norms)
    if not torch.isfinite(norms).all().item():
        raise RuntimeError("nonfinite motif bank weight change")
    return norms.tolist()


def emit(kind, **record):
    print(json.dumps({"kind": kind, **record}, allow_nan=False, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("motif", "untied", "dense"), default="motif")
    parser.add_argument("--banks", type=int, default=16,
                        help="Unique motifs or target motif budget for dense. Untied uses one bank per occurrence.")
    parser.add_argument("--occurrences", type=int, default=32)
    parser.add_argument("--seed", type=int, default=601)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    columns = 4
    banks = args.occurrences if args.variant == "untied" else args.banks
    if (args.occurrences < columns or args.occurrences % columns
            or not 1 <= banks <= args.occurrences or args.occurrences % banks):
        parser.error("occurrences must be a positive multiple of four and of the bank size")
    if min(args.batch_size, args.epochs) < 1 or min(args.seed, args.max_updates) < 0 or args.learning_rate <= 0:
        parser.error("batch size, epochs and learning rate must be positive; seed and update limit nonnegative")

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        properties = torch.cuda.get_device_properties(device)
        torch.cuda.reset_peak_memory_stats(device)
        emit("cuda", name=properties.name, total_memory_bytes=properties.total_memory,
             capability=torch.cuda.get_device_capability(device), version=torch.version.cuda)

    dataset = RegressionDataset("scaled", seed=args.seed)
    indicators = torch.eye(dataset.task_count, device=device)
    config = ModelConfig(dataset.input_dim + dataset.task_count, 1, num_types=banks, num_occurrences=args.occurrences,
                         q=3, m=48, p=16, max_fanin=2, num_readouts=columns)
    placements = [
        make_scale_placement(config, columns=columns, seed=args.seed, index=task)
        for task in range(dataset.task_count)
    ]
    topology = [(occ.start, occ.slot) for occ in placements[0].occurrences]
    topology_hash = hashlib.sha256(
        repr((topology, placements[0].incoming, placements[0].readouts)).encode()
    ).hexdigest()
    # Each entry contributes q biases and q-1 recurrent matrices.
    motif_budget = (banks * (config.q * config.m + (config.q - 1) * config.m**2)
                    + 2 * config.q * config.p * config.m + config.q * config.max_fanin
                    + (config.input_dim + 1) * config.p + columns * config.p + 1)
    if args.variant == "dense":
        model = TaskMLP(config.input_dim, motif_budget).to(device)
        routes = [None] * dataset.task_count
        accounting = {"affine_macs_per_example": sum(
            layer.weight.numel() for layer in model.layers if isinstance(layer, nn.Linear))}
    else:
        routes = placements
        if args.variant == "untied":
            config = replace(config, sharing="untied")
            routes = [
                replace(route, occurrences=tuple(
                    replace(occ, type_id=slot) for slot, occ in enumerate(route.occurrences)
                ))
                for route in placements
            ]
        model = SubgraphLibrary(config).to(device)
        accounting = model.parameter_counts(routes[0])
        if parameter_count(model) != motif_budget:
            raise RuntimeError("motif parameter count does not match the reference budget")
        for task, route in enumerate(routes):
            counts = Counter(occ.type_id for occ in route.occurrences)
            expected = args.occurrences // banks
            if len(counts) != banks or set(counts.values()) != {expected}:
                raise RuntimeError(f"task {task} does not use each bank {expected} times")
            for bank_id in range(banks):
                nodes = model.core_occurrences(route, bank_id)
                if Counter(phase for _, phase in nodes) != {phase: expected for phase in range(config.q)}:
                    raise RuntimeError(f"task {task} has inconsistent phase reuse for bank {bank_id}")
            emit("placement", task=task, bank_occurrences=dict(counts),
                 type_ids=[occ.type_id for occ in route.occurrences])

    emit("run", args=vars(args), model=asdict(config) if args.variant != "dense" else str(model),
         bank_entries=banks if args.variant != "dense" else 0, topology_sha256=topology_hash,
         dataset=dataset.summary(), task_conditioning="one_hot", trainable_parameters=parameter_count(model),
         reference_motif_parameters=motif_budget, accounting=accounting,
         torch=torch.__version__, parameter_device=str(next(model.parameters()).device))
    core = model.core if isinstance(model, SubgraphLibrary) else None
    initial_core = (
        tuple(tuple(parameter.detach().cpu().clone() for parameter in bank.parameters()) for bank in core)
        if core is not None else ()
    )
    emit("eval", epoch=0, updates=0, **evaluate(model, routes, indicators, dataset, args.batch_size, device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    updates = 0
    train_seconds = 0.0
    for epoch in range(1, args.epochs + 1):
        error_sum = torch.zeros((), device=device)
        rows = 0
        started = perf_counter()
        for batch in dataset.iter_batches("sft", args.batch_size, epoch=epoch - 1):
            x, y = batch.x.to(device), batch.y.to(device)
            optimizer.zero_grad(set_to_none=True)
            task = batch.task_id
            loss = F.mse_loss(model(task_input(x, task, indicators), routes[task]), y)
            loss.backward()
            if updates == 0 and core is not None:
                norms = bank_gradient_norms(core)
                emit("first_update", bank_gradient_norms=norms, task=batch.task_id, update=1,
                     zero_gradient_bank_ids=[i for i, norm in enumerate(norms) if norm == 0])
            optimizer.step()
            error_sum += loss.detach() * len(x)
            rows += len(x)
            updates += 1
            if updates == args.max_updates:
                break
        mse = error_sum.item() / rows
        elapsed = perf_counter() - started
        train_seconds += elapsed
        emit("train", epoch=epoch, rows=rows, updates=updates, mse=mse, seconds=elapsed)
        emit("eval", epoch=epoch, updates=updates, **evaluate(model, routes, indicators, dataset, args.batch_size, device))
        if updates == args.max_updates:
            break
    resources = {"train_seconds": train_seconds}
    if cuda:
        resources.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    if core is not None:
        changes = bank_weight_changes(core, initial_core)
        emit("bank_updates", updates=updates, bank_weight_delta_norms=changes,
             changed_bank_ids=[i for i, delta in enumerate(changes) if delta > 0],
             unchanged_bank_ids=[i for i, delta in enumerate(changes) if delta == 0])
    emit("resources", **resources)


if __name__ == "__main__":
    main()
