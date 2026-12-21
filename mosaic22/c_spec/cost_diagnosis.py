"""Recompute the cost of B1-exact sequential verification after the D-02 diagnostics."""
import argparse
import json
from pathlib import Path

from mosaic22.model.runtime import bound


SHA = {
    "draft": "389932207890318b6e97c224932ed098bbf71f57bc19287a3c7657cf8ef42ef4",
    "crop": "e56b2f44b98e0ac06b7b3c4f138b81f5a60a814fd733dc1d4298576c0e738ac5",
    "drift": "51ca57b499df3683b7b998865dba1e4f12c149efe0c762e1643c1eeeee7fd320",
}


def summarize(verify, crop, drift):
    arms = drift["forced_arms"]
    results = [{"arm": name, "next_id": row["argmax_id"], "top_two": row["top2_ids"],
                "margin": row["top2_margin"], "max_logit_delta": row["logits_max_abs_delta"],
                "first_hidden": row["first_hidden_difference"], "first_route": row["first_route_id_difference"]}
               for name, row in arms.items()]
    if (not crop["crop_isolation_pass"] or not drift["baseline_repeatable"] or drift["token_match"]
            or not drift["matched_historical_suffix"] or verify["accepted"] != 0):
        raise ValueError("Cost conclusions require the frozen diagnostic outcomes")
    baseline = verify["reference"]["decode_s"]
    tokens = verify["decoded_tokens"]
    measured_verify = verify["verify_s"]
    draft = verify["draft_s"]
    fork = verify["fork_s"]
    returns = {
        "B1": baseline, "D_01_measured_block_and_replay": verify["decode_s"],
        "best_sequential_only_plus_draft_estimate": baseline + draft,
        "block_then_sequential_recheck_plus_draft_and_copy_estimate": baseline + measured_verify + draft + fork,
        "zero_cost_native_crop_counterfactual_without_other_overhead": measured_verify + draft + fork,
    }
    return {
        "id": "D02-B1-exactness-and-cost",
        "sha256": SHA,
        "diagnosis": {"output_position_zero_based": drift["output_position"], "drift": results,
                      "crop_bounded_scenarios": [
                          {"retained": s["retained"], "same_block_crop_exact": s["same_block_crop_pass"],
                           "suffix_invariance": s["suffix_invariance_pass"],
                           "before_crop_versus_b1_visible_exact": [
                               arm["same_block_before_crop_vs_b1"]["visible_exact"] for arm in s["arms"]]}
                          for s in crop["scenarios"]],
                      "diagnostic_forward_calls": crop["forwards"], "diagnostic_ID_count": crop["tokens"]},
        "cost": {"verified_steps": tokens, "verified_proposals": verify["proposed"], "accepted": 0,
                 "time_s_for_10_percent": baseline / 1.10,
                 "scenarios": {k: {"decode_s": v, "tokens_per_s": tokens / v, "change_vs_b1": baseline / v - 1}
                               for k, v in returns.items()}},
        "decision": "No current block verifier can be admitted for B1-exact latency on these tested fixtures. "
                    "Clean sequential check preserves the B1 trajectory but already spends its full decode budget. "
                    "The D02 crop reproduced its own block trajectory. The B1 and block trajectories differ even before crop.",
        "scope": "Cost recombines measured phases of one P01 k=2 pair with 0/13 acceptance. "
                 "Estimates exclude additional scheduling costs. The independent P02 oracle assumes perfect proposals "
                 "and does not resolve trajectory equality on P01. No general impossibility result."
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in SHA:
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = {name: json.loads(bound(getattr(args, name), sha).read_bytes())["row"] for name, sha in SHA.items()}
    print(json.dumps(summarize(rows["draft"], rows["crop"], rows["drift"]), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
