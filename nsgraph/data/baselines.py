from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

from .budgets import static_hidden_budget


@dataclass(frozen=True)
class BaselineConfig:
    name: str
    family: str
    description: str
    mode: str
    boundary_mode: str
    adaptation: str
    params_budget: dict[str, Any]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def level1_budget_matched_baselines(*, q: int = 3, m: int = 32, p: int = 4, K: int = 8, R: int = 64, s: int = 4) -> dict[str, Any]:
    base = static_hidden_budget(K=K, R=R, q=q, m=m, p=p, s=s)
    # Budget regimes are explicit; actual encoder/head counts must be added by model code.
    baselines = [
        BaselineConfig(
            name="shared_open_boundary",
            family="proposed",
            description="Shared internal cores, open intermediate ports, boundary-only adaptation.",
            mode="coherent",
            boundary_mode="open",
            adaptation="boundary_only",
            params_budget=base,
            notes=["Primary H1 candidate.", "Use same meta-objective and support/query as controls."],
        ),
        BaselineConfig(
            name="independent_open_boundary",
            family="control_same_graph",
            description="Same DAG/placements/ports, independent internal weights per occurrence.",
            mode="independent",
            boundary_mode="open",
            adaptation="boundary_only",
            params_budget=base,
            notes=["Controls for topology+meta-learning without shared cores.", "Unique params higher than shared."],
        ),
        BaselineConfig(
            name="untied_same_dag",
            family="control_same_graph",
            description="Same DAG but untied internal weights; same boundary adaptation interface.",
            mode="untied",
            boundary_mode="open",
            adaptation="boundary_only",
            params_budget=base,
            notes=["Compare against coherent tying under identical adaptation budget."],
        ),
        BaselineConfig(
            name="closed_module_redistributed",
            family="control_h2",
            description="Closed module endpoints only; redistribute boundary budget to endpoints.",
            mode="coherent",
            boundary_mode="closed",
            adaptation="boundary_only",
            params_budget={**base, "closed_port_dim_default": q * p},
            notes=["Use explicit closed routes; keep encoder/head external dims fixed.", "Report actual measured params/calls."],
        ),
        BaselineConfig(
            name="independent_stage_assignment",
            family="control_h3",
            description="Same matrices/multiplicities but stage types chosen independently per phase.",
            mode="independent_stage",
            boundary_mode="open",
            adaptation="boundary_only",
            params_budget=base,
            notes=["Destroys whole-multilayer identity while preserving stage reuse."],
        ),
        BaselineConfig(
            name="compact_mlp_budget_matched",
            family="control_capacity",
            description="Ordinary compact MLP with matched total/adaptation budgets (tune width).",
            mode="mlp",
            boundary_mode="none",
            adaptation="head_or_boundary_equivalent",
            params_budget={"target_total_params": base["shared_hidden_total"], "target_adaptable_params": base["P_boundary_per_occurrence"] * R},
            notes=["Width selected on validation to match budgets, not by accuracy.", "Report FLOPs/time separately."],
        ),
        BaselineConfig(
            name="frozen_random_cores",
            family="control_h2_mech",
            description="Frozen random internal cores, train/adapt boundaries only.",
            mode="coherent",
            boundary_mode="open",
            adaptation="boundary_only",
            params_budget=base,
            notes=["Tests whether boundaries alone solve tasks."],
        ),
        BaselineConfig(
            name="head_only",
            family="control_adaptation",
            description="Adapt only head; keep cores and boundaries fixed.",
            mode="coherent",
            boundary_mode="open",
            adaptation="head_only",
            params_budget=base,
            notes=["Adaptation-location control."],
        ),
    ]
    return {
        "version": "level1-baselines-v1",
        "static_hidden_budget": base,
        "fairness_regimes": [
            "same_developed_graph_and_compute_independent_has_more_unique_params",
            "same_total_parameter_budget_width_adjusted_report_flops",
            "same_adaptable_parameter_budget",
        ],
        "baselines": [b.to_dict() for b in baselines],
    }
