"""S17 routed tiny model with independently scheduled physical slots and edges."""
from collections import Counter
from dataclasses import replace

import torch
from torch import nn

from a_inputs import digest
from codec_s17 import capture
from evolution_s17 import inventory, route_counts
from model_s17 import INVENTORY, LEVELS, PROJECTIONS, TILE_BOOK, TILES, RoutedLM, stored_fp16


def tensor_sha(tensor):
    return digest(tensor.detach().contiguous().numpy().tobytes())


class Plastic(nn.Module):
    def __init__(self, arm, settings):
        super().__init__()
        self.core = RoutedLM("local" if arm == "local" else "static",
                             learned=arm != "frozen_addresses")
        core = self.core
        self.settings = settings
        self.arm = arm
        self.edit_edges = arm in ("multi", "equal", "frozen_book", "frozen_addresses", "matched_edges")
        self.slow = arm in ("multi", "frozen_book", "frozen_edges", "frozen_addresses", "matched_edges")
        self.edge_period = settings["edge_period"] if self.slow else 1
        owners = torch.bincount(core.topology(), minlength=INVENTORY)
        common = owners.gt(1).nonzero().flatten()
        private = owners.eq(1).nonzero().flatten()
        used = torch.cat((common, private))
        self.register_buffer("bank_zero", torch.zeros_like(core.bank))
        self.register_buffer("live_slots", used)
        self.register_buffer("initial_book", core.bank.detach().clone())
        self.register_buffer("initial_router", core.router.clone())
        self.register_buffer("initial_ids", core.hard_ids())
        self.shared = nn.Parameter(core.bank.detach()[common].clone(),
                                   requires_grad=arm != "frozen_book" and bool(len(common)))
        self.private = nn.Parameter(core.bank.detach()[private].clone(),
                                    requires_grad=arm != "frozen_book")
        core.bank.requires_grad_(False)

        # Match the same lift/lane/code in another tile and projection.
        # Alternate the target projection across all four projections.
        if len(common):
            pairs = []
            for tile in range(TILES // 2):
                for lane in range(TILE_BOOK[1]):
                    for code in range(LEVELS):
                        source = (tile + lane + code) % PROJECTIONS
                        target = (source + 1 + (tile + code) % (PROJECTIONS - 1)) % PROJECTIONS
                        sub = lane * LEVELS + code
                        width = TILE_BOOK[1] * LEVELS
                        pairs.append(((source * TILES + tile) * width + sub,
                                      (target * TILES + tile + TILES // 2) * width + sub))
            pairs = torch.tensor(pairs, dtype=torch.long)
        else:
            pairs = torch.empty((0, 2), dtype=torch.long)
        self.register_buffer("pairs", pairs)
        self.register_buffer("original_slots", core.topology()[pairs].clone())
        self.register_buffer("hard_edges", torch.zeros(len(pairs), dtype=torch.bool))
        self.edge = nn.Parameter(torch.full((len(pairs),), settings["edge_start_logit"]),
                                 requires_grad=self.edit_edges)
        self.graph_events = Counter()
        self.address_changes = 0

    def bank(self):
        return self.bank_zero.index_copy(0, self.live_slots, torch.cat((self.shared, self.private)))

    def package(self):
        return replace(capture(self.core), books=self.bank().detach())

    def forward(self, tokens, *, surrogate=True):
        core = self.core
        bank = stored_fp16(self.bank())
        books = bank[core.router]
        if surrogate and self.edit_edges and torch.is_grad_enabled():
            probability = self.edge.sigmoid()
            paired = bank.detach()[self.original_slots]
            shift = (probability - probability.detach())[:, None] * (paired[:, 1] - paired[:, 0])
            shifts = torch.stack((shift, -shift), dim=1).reshape(-1, 2)
            books = books.reshape(-1, 2).index_add(0, self.pairs.flatten(), shifts).reshape_as(books)
        hidden = core.embed(tokens) + core.position(torch.arange(tokens.shape[1]))
        for index, block in enumerate(core.blocks):
            hidden = block(hidden, books[2 * index:2 * index + 2])
        return core.head(core.norm(hidden))

    @torch.no_grad()
    def update_edges(self):
        boundary = self.settings["edge_hysteresis"]
        proposal = torch.where(self.hard_edges, self.edge < -boundary, self.edge > boundary)
        pair_uses = route_counts(self.core)[self.pairs]
        both_used = pair_uses.gt(0).all(dim=-1)
        paired = self.bank().half().float()[self.original_slots]
        shift = (paired[:, 1] - paired[:, 0]).norm(dim=-1)
        scale = paired.norm(dim=-1).mean(dim=-1).clamp_min(0.15)
        safe = shift <= self.settings["edge_max_relative_vector_shift"] * scale
        accepted = proposal & both_used & safe
        self.graph_events["reviews"] += 1
        self.graph_events["pair_reviews"] += len(self.pairs)
        self.graph_events["hysteresis_kept"] += int((~proposal).sum())
        self.graph_events["proposals"] += int(proposal.sum())
        self.graph_events["rejected_inactive"] += int((proposal & ~both_used).sum())
        self.graph_events["rejected_vector_shift"] += int((proposal & both_used & ~safe).sum())
        self.graph_events["accepted"] += int(accepted.sum())
        self.hard_edges.logical_xor_(accepted)
        next_slots = torch.where(self.hard_edges[:, None], self.original_slots.flip(-1),
                                 self.original_slots)
        self.core.topology()[self.pairs.flatten()] = next_slots.flatten()

    @torch.no_grad()
    def audit(self):
        core = self.core
        router = core.topology()
        owners = torch.bincount(router, minlength=INVENTORY)
        initial_owners = torch.bincount(self.initial_router.flatten(), minlength=INVENTORY)
        if not torch.equal(owners, initial_owners):
            raise ValueError("Edge edits changed the physical ownership counts")
        uses = route_counts(core)
        active_edges = torch.bincount(router[uses > 0], minlength=INVENTORY)
        shared = owners > 1
        reused = active_edges >= 2
        bank = self.bank().half().float()
        displacement = (bank[shared] - self.initial_book[shared]).norm()
        total = int(uses.sum())
        topology = inventory(core)
        topology["active_shared_slots"] = int((shared & active_edges.gt(0)).sum())
        topology["shared_slots_with_multiple_active_edges"] = int(reused.sum())
        topology["shared_slots_with_multiple_active_edge_fraction"] = (
            int(reused.sum()) / int(shared.sum()) if shared.any() else 0.0
        )
        topology["structurally_shared_occurrence_fraction"] = int(uses[shared[router]].sum()) / total
        topology["actual_reused_occurrence_fraction"] = int(uses[reused[router]].sum()) / total
        topology["shared_book_sha256"] = tensor_sha(bank[shared])
        topology["shared_book_relative_l2_from_start"] = (
            float(displacement / self.initial_book[shared].norm().clamp_min(1e-12))
        )
        topology["shared_book_relative_l2_from_previous_checkpoint"] = (
            float((bank[shared] - self.previous_shared_book).norm()
                  / self.previous_shared_book.norm().clamp_min(1e-12))
            if hasattr(self, "previous_shared_book") else None
        )
        self.previous_shared_book = bank[shared].clone()
        topology["hard_addresses_cumulative_changes"] = self.address_changes
        topology["hard_addresses_different_from_start"] = int((core.hard_ids() != self.initial_ids).sum())
        topology["router_edges_different_from_start"] = int((core.router != self.initial_router).sum())
        topology["router_sha256"] = tensor_sha(core.router)
        topology["graph_pair_sha256"] = tensor_sha(self.pairs)
        topology["graph_events"] = dict(self.graph_events)
        return topology
