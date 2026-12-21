"""Recompute exact proposal-prefix matches using only saved open B1 tokens."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from mosaic22.draft.verify import SuffixDraft, accepted_prefix
from mosaic22.model.runtime import bound, token_sha


LOCK = "2193a73a35a24d83bd04d3fc353c10ba4f5e4b6259fea7b6b1e600f23df68c04"
LEARNED_PROFILE_SHA = "40e40e88e96f3ea34e8a6a3eb1750d3343add53735219de17f747298cf3e7000"
VERIFIER_AT_MEASUREMENT_SHA = "2f1d97a7507f456bd66b58297b6503d635376e62c63e6f0be0d7f4abf7666ed5"


def load(path, digest):
    return json.loads(bound(path, digest).read_bytes())


def describe(rows):
    observed = [row for row in rows if row["offered"]]
    hits = sum(row["match_length"] > 0 for row in rows)
    return {"decision_count": len(rows), "offered_decisions": len(observed), "first_token_matches": hits,
            "no_proposal_decisions": len(rows) - len(observed),
            "first_token_rate_over_decisions": hits / len(rows) if rows else None,
            "first_token_rate_when_offered": hits / len(observed) if observed else None,
            "mean_match_length_per_decision": mean(row["match_length"] for row in rows) if rows else None,
            "prefix_match_length_histogram": dict(sorted(Counter(row["match_length"] for row in rows).items())),
            "per_step": rows}


def learned_zero_matches(row, reference, profile):
    if (profile["commit"] != "e605a0f"
            or profile["model_and_worker"]["mosaic22/draft/verify.py"] != VERIFIER_AT_MEASUREMENT_SHA):
        raise ValueError("The learned proposal inference requires the original checker and replay behavior")
    steps = len(reference) - 1
    widths = [min(2, steps - at) for at in range(1, steps)]
    if not (row["stop"] in {"fixed", "pilot_cap"} and row["reference"]["stop"] == "fixed" and row["decoded_tokens"] == steps
            and row["token_match"] is True and reference == row["output_ids"] == row["reference"]["output_ids"]
            and row["output_token_sha256"] == token_sha(reference)
            and row["proposal_lengths"] == widths and row["accepted_lengths"] == [0] * len(widths)
            and row["accepted"] == 0 and row["proposed"] == sum(widths) and row["rollback_s"] > 0
            and len(row["iterator_s"]) == steps):
        raise ValueError("The learned proposal prefix lengths are not identifiable from this receipt")
    return [{"next_output_index": i, "offered": width, "max_k": width, "match_length": 0,
             "evidence": "inferred_from_zero_acceptance_and_exact_B1_emitted_id"}
            for i, width in enumerate(widths, 1)]


def suffix_matches(prompt, reference):
    draft = SuffixDraft(maximum=8)
    steps = len(reference) - 1
    rows = []
    for index in range(1, steps):
        width = min(2, steps - index)
        proposal = draft.propose(None, [*prompt, *reference[:index]], width, set())
        rows.append({"next_output_index": index, "max_k": width, "offered": len(proposal),
                     "match_length": accepted_prefix(proposal, reference[index:index + width]),
                     "evidence": "direct_offline_prefix_only_replay"})
    return rows


def cost(row, estimate_without_rollback=False):
    reference_rate = row["reference"]["decoded_tokens"] / row["reference"]["decode_s"]
    count = len(row["iterator_s"])
    elapsed = (row["draft_s"] + row["verify_s"] + row["fork_s"] if estimate_without_rollback
               else row["decode_s"])
    need = elapsed / count * reference_rate * 1.10
    return {"iteration_s": elapsed / count, "reference_tokens_per_s": reference_rate,
            "needed_emissions_per_iteration_for_10_percent": need,
            "needed_accepted_per_iteration_for_10_percent": need - 1,
            "status": "counterfactual_excluding_rollback_and_unattributed_cost"
            if estimate_without_rollback else "derived_from_measured_open_pair"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "learned-profile", "p01", "p02", "shared", "no-bank", "suffix-timing", "p02-reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    protocol = load(args.lock, LOCK)
    inputs = protocol["inputs"]
    rows = {name: load(getattr(args, name), inputs[name])["row"]
            for name in ("shared", "no_bank", "suffix_timing", "p02_reference")}
    prompts = {key: load(getattr(args, key.lower()), digest)["ids"][:256] for key, digest in inputs["sources"].items()}
    reference = {"P01": rows["shared"]["reference"]["output_ids"], "P02": rows["p02_reference"]["reference"]["output_ids"]}
    for name, row in rows.items():
        source = "P02" if name == "p02_reference" else "P01"
        baseline = row["reference"]
        if (len(prompts[source]) != 256 or token_sha(prompts[source]) != row["input_sha256"]
                or baseline["output_ids"] != reference[source] or baseline["stop"] != "fixed"
                or baseline["decoded_tokens"] != len(reference[source]) - 1):
            raise ValueError("Unbound or divergent saved sequential reference")
    profile = load(args.learned_profile, LEARNED_PROFILE_SHA)
    by_arm = {arm: learned_zero_matches(rows[arm], reference["P01"], profile) for arm in ("shared", "no_bank")}
    by_arm["suffix"] = suffix_matches(prompts["P01"], reference["P01"])
    paired = {arm: {"full_k2": describe([r for r in results if r["max_k"] == 2]),
                   "clipped_k1": describe([r for r in results if r["max_k"] == 1])}
              for arm, results in by_arm.items()}
    secondary = suffix_matches(prompts["P02"], reference["P02"])
    output = {"id": protocol["id"], "lock_sha256": LOCK, "matched_independent_sources": 1,
              "p01_common_decision_points": 6, "p01": paired, "suffix_only_additional_sources": 1,
              "learned_evidence": {"profile_sha256": LEARNED_PROFILE_SHA,
                  "verifier_sha256": VERIFIER_AT_MEASUREMENT_SHA,
                  "inference": "Zero accepted implies the first proposal differs from the block prediction. "
                  "That first block prediction was emitted and was identical to the exact B1 token in each mapped decision. "
                  "Any failed replay check, mismatched sequence or incomplete decision map prevents this inference.",
                  "other_positions_or_sources": "unknown"},
              "p02_suffix": {"full_k2": describe([r for r in secondary if r["max_k"] == 2]),
                             "clipped_k1": describe([r for r in secondary if r["max_k"] == 1])},
              "cost": {arm: cost(rows[arm]) for arm in ("shared", "no_bank", "suffix_timing")},
              "shared_cost_without_rollback": cost(rows["shared"], True),
              "limitations": ["One matched independent source. Overlapping prefixes do not increase the source count.",
                              "Learned proposal IDs and hidden states are unavailable, so other learned prefixes or k cannot be scored.",
                              "Suffix cost comes from the actual earlier trajectory that diverged from B1. "
                              "The offline prefix score does not demonstrate exact generation or wall speed."]}
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
