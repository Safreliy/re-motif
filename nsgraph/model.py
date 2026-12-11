"""Reference implementation of the placed neural subgraph library."""

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor, nn
from torch.nn import functional as F


Node = tuple[int, int]
ENCODER: Node = (-1, 0)
Boundary = dict[str, Tensor]


@dataclass(frozen=True)
class Occurrence:
    type_id: int
    start: int
    slot: int
    phase_types: tuple[int, ...] | None = None


@dataclass(frozen=True)
class Placement:
    occurrences: tuple[Occurrence, ...]
    incoming: Mapping[Node, tuple[Node, ...]]
    readouts: tuple[Node, ...]


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int
    output_dim: int
    num_types: int = 8
    num_occurrences: int = 64
    q: int = 3
    m: int = 32
    p: int = 4
    max_fanin: int = 4
    num_readouts: int = 1
    sharing: str = "coherent"
    ports: str = "open"
    closed_port_width: int | None = None

    def __post_init__(self):
        if min(self.input_dim, self.output_dim, self.num_types, self.num_occurrences,
               self.m, self.p, self.max_fanin, self.num_readouts) < 1 or self.q < 2:
            raise ValueError("model dimensions must be positive and q >= 2")
        if self.sharing not in {"coherent", "independent", "untied"}:
            raise ValueError(f"unknown sharing policy {self.sharing!r}")
        if self.closed_port_width is not None and self.closed_port_width < self.p:
            raise ValueError("closed_port_width cannot be smaller than p")
        if self.ports not in {"open", "closed"}:
            raise ValueError(f"unknown port policy {self.ports!r}")


class SubgraphLibrary(nn.Module):
    """Store one parameter per bank entry and expand only boundary variables."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        c = config
        banks = c.num_occurrences if c.sharing == "untied" else c.num_types
        self.core = nn.ModuleList(
            nn.ModuleList(
                nn.ParameterDict({
                    **{"bias": nn.Parameter(torch.zeros(c.m))},
                    **({"weight": self._matrix(c.m, c.m)} if t else {}),
                })
                for t in range(c.q)
            )
            for _ in range(banks)
        )
        self.prior = nn.ParameterDict()
        for phase in range(c.q):
            if c.ports == "open" or phase == 0:
                self.prior[f"U{phase}"] = self._matrix(c.m, self.port_width)
                if c.max_fanin > 1:
                    self.prior[f"A{phase}"] = nn.Parameter(torch.zeros(c.max_fanin))
            if c.ports == "open" or phase == c.q - 1:
                self.prior[f"V{phase}"] = self._matrix(self.port_width, c.m)

        self.encoder = nn.Linear(c.input_dim, c.p)
        self.head = nn.Linear(c.num_readouts * c.p, c.output_dim)

    @staticmethod
    def _matrix(rows: int, cols: int) -> nn.Parameter:
        value = torch.empty(rows, cols)
        nn.init.uniform_(value, -1 / sqrt(cols), 1 / sqrt(cols))
        return nn.Parameter(value)

    @property
    def port_width(self) -> int:
        c = self.config
        return c.p if c.ports == "open" else (c.closed_port_width or c.q * c.p)

    def _plan(self, placement: Placement):
        c = self.config
        occurrences = placement.occurrences
        if len(occurrences) != c.num_occurrences:
            raise ValueError("unexpected number of occurrences")
        if len(placement.readouts) != c.num_readouts or len(set(placement.readouts)) != c.num_readouts:
            raise ValueError("unexpected number of distinct readouts")
        levels = {}
        occupied = set()
        for r, occurrence in enumerate(occurrences):
            if not (0 <= occurrence.type_id < c.num_types):
                raise ValueError("occurrence type outside bank")
            if occurrence.start < 0 or occurrence.slot < 0:
                raise ValueError("placement coordinates must be nonnegative")
            if c.sharing == "independent":
                stage_types = occurrence.phase_types
                if (stage_types is None or len(stage_types) != c.q
                        or any(not 0 <= k < c.num_types for k in stage_types)):
                    raise ValueError("independent sharing requires a valid type at every phase")
            for phase in range(c.q):
                level = occurrence.start + phase
                coord = (level, occurrence.slot)
                if coord in occupied:
                    raise ValueError("occurrences overlap")
                occupied.add(coord)
                levels[r, phase] = level
        if c.sharing == "independent":
            counts = Counter(occ.type_id for occ in occurrences)
            for phase in range(c.q):
                if Counter(occ.phase_types[phase] for occ in occurrences) != counts:
                    raise ValueError("independent stages must preserve each type's multiplicity")

        outputs = set(placement.readouts)
        for target, sources in placement.incoming.items():
            if target not in levels or not 1 <= len(sources) <= c.max_fanin:
                raise ValueError("invalid input port or fan-in")
            if len(set(sources)) != len(sources):
                raise ValueError("duplicate routing edge")
            if c.ports == "closed" and target[1] != 0:
                raise ValueError("closed input ports belong to the first phase")
            for source in sources:
                if source == ENCODER:
                    continue
                if source not in levels or levels[source] >= levels[target]:
                    raise ValueError("routing edge violates the topological order")
                outputs.add(source)
        if not outputs <= levels.keys():
            raise ValueError("unknown output port")
        if c.ports == "closed" and any(phase != c.q - 1 for _, phase in outputs):
            raise ValueError("closed output ports belong to the last phase")
        order = sorted(levels, key=levels.__getitem__)
        reachable = {ENCODER}
        for r, phase in order:
            node = (r, phase)
            if (r, phase - 1) in reachable or any(
                source in reachable for source in placement.incoming.get(node, ())
            ):
                reachable.add(node)
        if not set(placement.readouts) <= reachable:
            raise ValueError("every readout must be reachable from the encoder")
        return order, outputs

    def validate_placement(self, placement: Placement) -> None:
        self._plan(placement)

    @staticmethod
    def _key(kind: str, node: Node) -> str:
        r, phase = node
        return f"{kind}.{r}.{phase}"

    def _active_widths(self, placement: Placement, outputs: set[Node]):
        """Limit external-only ports to the fixed encoder/head channel count."""
        internal_sources = {
            source for sources in placement.incoming.values() for source in sources
            if source != ENCODER
        }
        widths_in = {
            node: self.config.p if tuple(sources) == (ENCODER,) else self.port_width
            for node, sources in placement.incoming.items()
        }
        widths_out = {
            node: self.port_width if node in internal_sources else self.config.p
            for node in outputs
        }
        return widths_in, widths_out

    def _initial_boundary(self, placement: Placement, outputs: set[Node]) -> Boundary:
        widths_in, widths_out = self._active_widths(placement, outputs)
        gamma = {}
        for node, sources in placement.incoming.items():
            phase = node[1]
            gamma[self._key("U", node)] = self.prior[f"U{phase}"][:, :widths_in[node]].clone()
            if len(sources) > 1:
                gamma[self._key("A", node)] = self.prior[f"A{phase}"][:len(sources)].clone()
        for node in sorted(outputs):
            gamma[self._key("V", node)] = self.prior[f"V{node[1]}"][:widths_out[node]].clone()
        return gamma

    def initial_boundary(self, placement: Placement) -> Boundary:
        """Create differentiable, independently updatable fast weights."""
        _, outputs = self._plan(placement)
        return self._initial_boundary(placement, outputs)

    def _bank_index(self, placement: Placement, node: Node) -> int:
        r, phase = node
        occurrence = placement.occurrences[r]
        if self.config.sharing == "untied":
            return r
        if self.config.sharing == "independent":
            return occurrence.phase_types[phase]
        return occurrence.type_id

    def core_parameter_names(self, bank_id: int) -> tuple[str, ...]:
        """Return names for a bank-wide functional intervention."""
        if not 0 <= bank_id < len(self.core):
            raise ValueError("bank ID outside bank")
        return tuple(f"core.{bank_id}.{name}" for name, _ in self.core[bank_id].named_parameters())

    def core_occurrences(self, placement: Placement, bank_id: int) -> tuple[Node, ...]:
        order, _ = self._plan(placement)
        self.core_parameter_names(bank_id)
        return tuple(node for node in order if self._bank_index(placement, node) == bank_id)

    def forward(
        self,
        x: Tensor | None,
        placement: Placement,
        boundary: Mapping[str, Tensor] | None = None,
        *,
        initialize_boundary: bool = False,
        return_states: bool = False,
    ):
        order, outputs = self._plan(placement)
        if initialize_boundary:
            return self._initial_boundary(placement, outputs)
        if boundary is None:
            boundary = self._initial_boundary(placement, outputs)
        encoded = self.encoder(x)
        exports = {ENCODER: encoded}
        states = {}
        for r, phase in order:
            node = (r, phase)
            stage = self.core[self._bank_index(placement, node)][phase]
            hidden = stage["bias"]
            if phase:
                hidden = F.linear(states[r, phase - 1], stage["weight"], hidden)
            sources = placement.incoming.get(node, ())
            if sources:
                message = exports[sources[0]]
                if len(sources) > 1:
                    routed = [exports[source] for source in sources]
                    if ENCODER in sources and self.port_width != self.config.p:
                        index = sources.index(ENCODER)
                        routed[index] = F.pad(encoded, (0, self.port_width - self.config.p))
                    messages = torch.stack(routed, dim=-2)
                    alpha = boundary[self._key("A", node)].softmax(dim=0)
                    message = (messages * alpha[:, None]).sum(dim=-2)
                hidden = hidden + F.linear(message, boundary[self._key("U", node)])
            hidden = F.silu(hidden)
            if hidden.shape != (*encoded.shape[:-1], self.config.m):
                hidden = hidden.expand(*encoded.shape[:-1], self.config.m)
            states[node] = hidden
            if node in outputs:
                exports[node] = F.linear(hidden, boundary[self._key("V", node)])
        readouts = [exports[node][..., :self.config.p] for node in placement.readouts]
        prediction = self.head(torch.cat(readouts, dim=-1))
        return (prediction, states) if return_states else prediction

    def parameter_counts(self, placement: Placement) -> dict[str, int]:
        order, outputs = self._plan(placement)
        c = self.config
        core = sum(p.numel() for p in self.core.parameters())
        prior = sum(p.numel() for p in self.prior.parameters())
        encoder = sum(p.numel() for p in self.encoder.parameters())
        head = sum(p.numel() for p in self.head.parameters())
        widths_in, widths_out = self._active_widths(placement, outputs)
        ports = c.m * (sum(widths_in.values()) + sum(widths_out.values()))
        routing = sum(len(sources) for sources in placement.incoming.values() if len(sources) > 1)
        adapted = ports + routing
        uses = len(placement.occurrences) * (c.q - 1)
        affine_macs = (uses * c.m**2 + ports
                       + c.input_dim * c.p + c.num_readouts * c.p * c.output_dim)
        return dict(
            core=core, prior=prior, encoder=encoder, head=head, boundary=ports,
            routing=routing, adaptation=adapted, prior_total=core + prior + encoder + head,
            adapted_total=core + adapted + encoder + head,
            serialized_with_prior=core + prior + adapted + encoder + head,
            expanded_core=len(order) * c.m + uses * c.m**2,
            occurrences=len(placement.occurrences), core_matrix_calls=uses,
            import_calls=len(placement.incoming), export_calls=len(outputs),
            affine_macs_per_example=affine_macs,
            routing_edges=sum(map(len, placement.incoming.values())),
        )
