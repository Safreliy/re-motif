"""Read-only gate/up gradient and one-step probe selector for hypothesis 2."""
import math

import numpy as np

EPS = 1e-12
COSINE = 0.10


def probe(gradients, loss_delta):
    """Summarize each candidate in input order, with gate then up site order.

    Inputs have shape [batch, candidate, 2, coordinate] and
    [batch, candidate, 2]. Delta is absolute MSE after minus before.
    """
    grad = np.asarray(gradients, dtype=np.float64)
    delta = np.asarray(loss_delta, dtype=np.float64)
    if grad.ndim != 4 or grad.shape[2] != 2 or grad.shape[:-1] != delta.shape:
        raise ValueError("expected grad [batch, candidate, 2, coordinate] and delta [batch, candidate, 2]")
    if grad.shape[0] < 2 or grad.shape[-1] == 0 or not (np.isfinite(grad).all() and np.isfinite(delta).all()):
        raise ValueError("two or more finite independent batches and nonempty coordinates are required")

    batch_count, candidates = grad.shape[:2]
    votes = math.ceil(0.75 * batch_count)
    norm = np.linalg.norm(grad, axis=-1)
    informative = (norm > EPS).all(axis=2)
    dot = np.sum(grad[:, :, 0] * grad[:, :, 1], axis=-1)
    cosine = np.zeros_like(dot)
    np.divide(dot, norm.prod(axis=2), out=cosine, where=informative)
    np.clip(cosine, -1, 1, out=cosine)

    results = []
    for candidate in range(candidates):
        usable = informative[:, candidate]
        values = cosine[:, candidate][usable]
        changes = delta[:, candidate]
        n_usable = int(usable.sum())
        median = float(np.median(values)) if n_usable else None
        improved = np.sum((changes < -EPS).all(axis=1) & usable)
        harmed = int(np.max(np.sum((changes > EPS) & usable[:, None], axis=0)))
        positive = int(np.sum(values > 0))
        negative = int(np.sum(values < 0))
        if n_usable < votes:
            status, recommendation = "near_zero_or_stationary", "refuse"
        elif median <= -COSINE and negative >= votes:
            status, recommendation = "stable_conflict", "split"
        elif harmed >= votes:
            status, recommendation = "site_harm", "split"
        elif median >= COSINE and positive >= votes and improved >= votes:
            status, recommendation = "stable_agreement", "tie"
        else:
            status, recommendation = "unstable_or_no_joint_gain", "refuse"

        results.append({
            "candidate": candidate,
            "cosine": [float(value) if ok else None for value, ok in zip(cosine[:, candidate], usable)],
            "norm": norm[:, candidate].tolist(),
            "loss_delta": changes.tolist(),
            "median_cosine": median,
            "informative_batches": n_usable,
            "required_votes": votes,
            "positive_batches": positive,
            "negative_batches": negative,
            "both_improved_batches": int(improved),
            "worst_site_harmed_batches": harmed,
            "status": status,
            "recommendation": recommendation,
        })
    return results


def split_factor(right):
    """Clone a tied FP16 right factor, preserving both projected outputs."""
    factor = np.asarray(right)
    if factor.ndim not in (1, 2):
        raise ValueError("expected an atom vector or a factor matrix")
    return factor.copy(), factor.copy()
