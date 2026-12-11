from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np


def make_h2_closed_redistribution(open_p: int = 4, q: int = 3, m: int = 32) -> dict[str, Any]:
    """Compute redistributed closed-endpoint budget.

    Open boundary per occurrence: 2*q*m*p (U and V on every phase).
    Closed redistributed (endpoints only): 2*m*p_closed. Choose p_closed = q*p by default.
    """
    open_boundary = 2 * q * m * open_p
    p_closed = q * open_p
    closed_boundary = 2 * m * p_closed
    return {
        "open_p": open_p,
        "q": q,
        "m": m,
        "open_boundary_params_per_occurrence": open_boundary,
        "closed_p_endpoint": p_closed,
        "closed_boundary_params_per_occurrence": closed_boundary,
        "matches_open_boundary": closed_boundary == open_boundary,
        "note": "Counts boundary matrices only; routing coeffs/endpoints reported separately by model.",
    }


def make_h3_stage_permutation(*, n_types: int = 8, q: int = 3, seed: int = 0) -> dict[str, Any]:
    """Independent stage assignment control.

    For each occurrence phase, sample a stage type independently (same bank size/multiplicities target).
    This preserves per-stage matrix reuse but breaks coherent whole-module identity.
    """
    rng = np.random.default_rng(seed)
    # template: one assignment per phase; occurrences can sample from these templates.
    phase_types = [rng.integers(0, n_types, size=(n_types,)).astype(int).tolist() for _ in range(q)]
    return {
        "n_types": n_types,
        "q": q,
        "seed": seed,
        "phase_type_templates": phase_types,
        "invariant": "same matrix shapes/counts; stage identity no longer tied across phases",
    }


def verify_h3_invariants(coherent: dict[str, Any], independent_stage: dict[str, Any]) -> dict[str, bool]:
    return {
        "same_n_types": coherent.get("n_types") == independent_stage.get("n_types"),
        "same_q": coherent.get("q") == independent_stage.get("q"),
        "independent_templates_present": len(independent_stage.get("phase_type_templates", [])) == coherent.get("q"),
    }
