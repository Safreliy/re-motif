"""Verify published arithmetic without accessing experiment data or accelerators."""

import json
import math
from pathlib import Path


DATA = Path(__file__).with_name("results.json")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def close(actual: float, expected: float, tolerance: float, label: str) -> None:
    require(
        math.isclose(actual, expected, rel_tol=0, abs_tol=tolerance),
        f"{label}: recalculated {actual:.12g}, expected {expected:.12g}",
    )


def percent_change(candidate: float, control: float) -> float:
    return 100 * (candidate / control - 1)


def reduction(candidate: int, control: int) -> float:
    return -percent_change(candidate, control)


def verify_q4(q4: dict) -> None:
    arms = q4["arms"]
    for name, arm in arms.items():
        close(math.exp(arm["mean_nll"]), arm["ppl"], 0.000002, name)
    fixed_shared = arms["fixed_shared"]["mean_nll"]
    fixed_private = arms["fixed_private"]["mean_nll"]
    learned_shared = arms["learned_shared"]["mean_nll"]
    learned_private = arms["learned_private"]["mean_nll"]
    effects = q4["effects_pct"]
    for name, delta_nll in (
        ("learned_placement_shared", learned_shared - fixed_shared),
        ("learned_placement_private", learned_private - fixed_private),
        (
            "binding_interaction",
            (learned_shared - learned_private) - (fixed_shared - fixed_private),
        ),
        ("learned_shared_vs_qera_small", learned_shared - arms["qera_small"]["mean_nll"]),
    ):
        close(100 * math.expm1(delta_nll), effects[name], 0.00002, name)
    require(effects["binding_interaction_familywise_95_ci"][0] > 0,
            "the observed interaction excludes a gain in the expected direction")
    gate = q4["dev_gate"]
    require(gate["familywise_95_ci_pct"][1] > gate["max_upper_penalty_pct"]
            and not gate["eligible_for_held_out"], "the Q4 dev gate must remain closed")
    print("Q4 placement and interaction match the published NLL.")


def verify_s4(s4: dict) -> None:
    arms = s4["arms"]
    for item in s4["held_out_contrasts"]:
        candidate, reference = arms[item["candidate"]], arms[item["control"]]
        delta = percent_change(candidate["ppl"], reference["ppl"])
        close(delta, item["delta_pct"], 0.001, f"S4 {item['candidate']} vs {item['control']}")
        require(item["ci95_pct"][0] <= item["delta_pct"] <= item["ci95_pct"][1],
                "S4 effect lies outside the reported interval")
        require(0 <= item["books_improved"] <= s4["books"], "S4 book count is out of range")
    smaller = arms["functional12_private_fixed"]
    full = arms["h4_private_fixed"]
    saving = reduction(smaller["repair_bytes"], full["repair_bytes"])
    mac_saving = reduction(smaller["repair_mac_per_token"], full["repair_mac_per_token"])
    whole_saving = reduction(smaller["full_model_bytes"], full["full_model_bytes"])
    close(saving, 33.326, 0.001, "S4 repair byte saving")
    close(mac_saving, 33.333, 0.001, "S4 repair MAC saving")
    close(whole_saving, 0.179, 0.001, "S4 full-model byte saving")

    fanout = s4["fanout_exploration"]
    sites, rank = fanout["sites"], fanout["rank"]
    right_mac = rank * fanout["input_width"]
    left_mac = sites * rank * fanout["output_height"]
    for level in fanout["levels"]:
        groups, remainder = divmod(sites, level["fanout"])
        require(remainder == 0, "S4 fan-out does not divide the evaluated sites")
        require(level["projections_same_input"] == groups, "S4 reused projection count")
        require(level["projections_distinct_input"] == sites, "S4 distinct projection count")
        require(level["mac_same_input"] == groups * right_mac + left_mac, "S4 reused MAC")
        require(level["mac_distinct_input"] == sites * right_mac + left_mac, "S4 distinct MAC")
        require(level["repair_bytes"] == 2 * level["mac_same_input"] + fanout["metadata_bytes"],
                "S4 FP16 factor and metadata sizes")
    fanout_saving = reduction(fanout["levels"][-1]["repair_bytes"],
                             fanout["levels"][0]["repair_bytes"])
    close(fanout_saving, 17.46, 0.005, "S4 fan-out byte saving")
    print(f"S4 reduction: bytes {saving:.3f}% / MAC {mac_saving:.3f}% / full model {whole_saving:.3f}%.")


def verify_s5(s5: dict) -> None:
    mask = s5["same_mask"]
    for corpus in ("brown", "pg19"):
        pair = mask[corpus]
        close(percent_change(pair["shared_ppl"], pair["private_ppl"]),
              pair["delta_pct"], 0.0001, f"S5 same-mask {corpus}")
        require(pair["simultaneous_upper_pct"] > 0, "S5 shared improvement was unresolved")
    placement = s5["placement_fixed"]
    close(reduction(*placement["full_model_bytes"]), 0.179, 0.001, "S5 full-model saving")
    require(placement["repair_bytes"][0] == mask["repair_bytes_each"]
            and placement["repair_mac_per_token"][0] == mask["repair_mac_per_token_each"],
            "S5 Functional-12 cost differs between reports")
    reinvestment = s5["reinvestment_fixed18"]
    close(reduction(reinvestment["full_model_bytes_reuse"],
                    reinvestment["full_model_bytes_private"]), 0.012, 0.001,
          "S5 B18 full-model saving")
    require(not reinvestment["eligible_for_held_out"], "S5 reinvestment did not pass admission")
    print("S5 matched-mask exploration and reported cost reductions verified.")


def verify_s5_confirmation(confirmation: dict) -> None:
    contrasts = confirmation["contrasts"]
    arms = confirmation["arms"]
    require(len(contrasts) == 2, "S5 has two frozen primary comparisons")
    close(len(contrasts) * confirmation["family_alpha_per_comparison"], 0.05,
          0.000001, "S5 family error rate")
    for label, contrast in contrasts.items():
        candidate, control = arms[contrast["candidate"]], arms[contrast["control"]]
        delta = percent_change(candidate["ppl"], control["ppl"])
        close(delta, contrast["delta_pct"], 0.0001, f"S5 confirmation {label}")
        require(contrast["paired_ci95_pct"][0] <= contrast["delta_pct"] <= contrast["paired_ci95_pct"][1],
                f"S5 confirmation {label} interval")
        upper = contrast["simultaneous_upper_pct"]
        limit = contrast["max_upper_pct"]
        if label == "shared_h4":
            gate = upper < limit
            for key in ("repair_bytes", "repair_mac_per_token", "full_model_bytes"):
                require(candidate[key] == control[key], f"S5 H4 had unequal {key}")
        else:
            saving = reduction(candidate["repair_bytes"], control["repair_bytes"])
            gate = upper <= limit and saving >= 25 and (
                candidate["repair_mac_per_token"] <= control["repair_mac_per_token"]
            )
            close(saving, 33.326, 0.001, "S5 confirmed repair byte saving")
            close(reduction(candidate["full_model_bytes"], control["full_model_bytes"]),
                  0.179, 0.001, "S5 confirmed full-model byte saving")
        require(gate == contrast["passes_gate"], f"S5 confirmation {label} gate")
    print("S5 held-out baseline comparisons and reported admission decisions verified.")


def verify_microbenchmark(kaggle: dict) -> None:
    cases = kaggle["cases"]
    for name, printed in (
        ("reuse_vs_independent", 0.967),
        ("fused_vs_independent", 1.110),
        ("folded_vs_fused", 3.035),
    ):
        record = kaggle[name]
        close(record["median_ratio"], printed, 0.0005, f"Kaggle T4 {name}")
        require(0 <= record["wins"] <= cases, f"Kaggle T4 {name} count")
    print(f"Kaggle T4 summary verified for {cases} synthetic shapes.")


def main() -> None:
    evidence = json.loads(DATA.read_text(encoding="utf-8"))
    require(evidence["schema"] == 1, "unknown aggregate format")
    verify_q4(evidence["q4"])
    verify_s4(evidence["s4"])
    verify_s5(evidence["s5"])
    verify_s5_confirmation(evidence["s5"]["held_out_baseline"])
    verify_microbenchmark(evidence["kaggle_t4"])


if __name__ == "__main__":
    main()
