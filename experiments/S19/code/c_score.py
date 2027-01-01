"""C matched byte episodes, counterfactual NLL, and sequential selection costs."""
from collections import Counter
from dataclasses import dataclass
from math import fsum, log
from time import monotonic_ns

import numpy as np

from a_inputs import digest
from c_router import B_PATCHES, FAMILIES

LOG2 = log(2)
UNKNOWN = 4


@dataclass(frozen=True)
class Episodes:
    values: np.ndarray
    domains: np.ndarray
    owners: np.ndarray
    documents: tuple
    phases: np.ndarray

    def select(self, mask):
        return Episodes(self.values[mask], self.domains[mask], self.owners[mask],
                        self.documents, self.phases[mask])

    def fingerprint(self):
        return {
            "episodes": len(self.values), "bytes_per_episode": self.values.shape[1],
            "ordered_episode_hashes_sha256": digest(b"".join(bytes.fromhex(digest(row.tobytes()))
                                                            for row in self.values)),
            "domains_phases_sha256": digest(self.domains.astype("<i4").tobytes()
                                            + self.phases.astype("<i4").tobytes()),
        }


def pure_episodes(panels, cfg):
    values, domains, owners, documents = [], [], [], []
    for label, domain in enumerate(cfg["domains"]):
        panel = panels[domain]
        values.append(panel.values)
        domains.append(np.full(len(panel.values), label))
        owners.append(np.asarray(panel.document_index) + len(documents))
        documents.extend(panel.documents)
    windows = np.concatenate(values)
    if windows.shape[1] != cfg["pure_window_bytes"]:
        raise ValueError("C/B window geometry mismatch")
    return Episodes(windows, np.concatenate(domains), np.concatenate(owners),
                    tuple(documents), np.full(len(windows), -1))


def stress_episodes(pure, cfg, *, shuffled=False):
    """A byte stream of contiguous 48-byte segments, with no route hints at boundaries."""
    rng = np.random.default_rng(cfg["stress_rng_seed"])
    corrupt = np.random.default_rng(cfg["stress_rng_seed"] + 1)
    available = [np.flatnonzero(pure.domains == code) for code in range(4)]
    count = min(cfg["stress_windows_per_domain"], min(map(len, available)))
    if count == 0:
        raise ValueError("A C stress source is empty")
    samples = [rng.permutation(indices)[:count] for indices in available]
    width, step, segment_len = (cfg[k] for k in ("prefix_bytes", "stress_target_bytes", "stress_segment_bytes"))
    if segment_len > pure.values.shape[1] or width > step or segment_len % step:
        raise ValueError("Unsupported C stress geometry")

    windows, truth, owners, phases = [], [], [], []
    prefix, previous = None, None
    for take in range(count):
        order = rng.permutation(4).tolist()
        if order[0] == previous:
            order[0], order[1] = order[1], order[0]
        for domain in order:
            row = samples[domain][take]
            segment = pure.values[row, :segment_len]
            if shuffled:
                segment = corrupt.permutation(segment)
            for start in range(0, segment_len, step):
                delivered = segment[start:start + step]
                if prefix is not None:
                    windows.append(np.concatenate((prefix, delivered)))
                    truth.append(UNKNOWN if shuffled else domain)
                    owners.append(pure.owners[row])
                    phases.append(start // step)
                prefix = delivered[-width:]
        previous = order[-1]
    result = Episodes(np.stack(windows), np.array(truth), np.array(owners), pure.documents, np.array(phases))
    if not np.array_equal(result.values[:-1, -width:], result.values[1:, :width]):
        raise ValueError("C stress lost byte-stream continuity")
    return result


def episode_sets(panels, cfg):
    pure = pure_episodes(panels, cfg)
    stress = stress_episodes(pure, cfg)
    unknown = stress_episodes(pure, cfg, shuffled=True)
    return {"pure": pure, "stress": stress, "unknown": unknown}


def panel_audit(sets, cfg):
    pure = sets["pure"]
    width = cfg["prefix_bytes"]
    full = [{digest(row.tobytes()) for row in pure.values[pure.domains == i]} for i in range(4)]
    prefix_set = {row[:width].tobytes() for row in pure.values}
    target_set = {row[width:].tobytes() for row in pure.values}
    return {"panels": {name: episodes.fingerprint() for name, episodes in sets.items()},
            "scored_prefix_unique": len(prefix_set), "scored_target_suffix_unique": len(target_set),
            "full_scored_window_cross_domain_intersections": {
                domain: {other: len(full[i] & full[j]) for j, other in enumerate(cfg["domains"])}
                for i, domain in enumerate(cfg["domains"])
            }}


def bundles(seed, scratch):
    import json
    from b_codec import checked_read

    start = monotonic_ns()
    raw = B_PATCHES.read_bytes()
    row = json.loads(raw)["seeds"][str(seed)]
    base = checked_read(row["base"], scratch)
    patches = {domain: checked_read(record, scratch) for domain, record in row["patches"].items()}
    return base, patches, {
        "manifest_file_bytes": len(raw), "base_file_bytes": len(base),
        "patch_file_bytes": {key: len(raw) for key, raw in patches.items()},
        "verified_manifest_and_payload_read_seconds": (monotonic_ns() - start) / 1e9,
    }


def route_integrity(seed, switcher, scratch, sample):
    import torch
    from b_codec import load_route

    probe = torch.from_numpy(sample[:8, :-1].astype(np.int64))
    with torch.inference_mode():
        snapshots = {}
        original = load_route(B_PATCHES, seed, "wt", scratch)
        base_state = {key: value.clone() for key, value in original.state_dict().items()}
        base_logits = original(probe)
        for domain in ("pg_sql", "pg_ops", "brown", "wt"):
            active = switcher.switch(domain)
            reference = load_route(B_PATCHES, seed, domain, scratch) if domain != "wt" else original
            active_state = active.state_dict()
            tensors = all(torch.equal(tensor, active_state[key])
                          for key, tensor in reference.state_dict().items())
            logits = torch.equal(reference(probe), active(probe))
            snapshots[domain] = {"state_dict_equal": tensors, "hard_logits_exact": logits}
            if not tensors or not logits:
                raise ValueError("C deployment route differs from the published B route")
        restored = switcher.switch("wt")
        fallback = (all(torch.equal(restored.state_dict()[k], v) for k, v in base_state.items())
                    and torch.equal(restored(probe), base_logits))
        if not fallback:
            raise ValueError("C cannot exactly restore the WT base")
    return {"route_matches_B": snapshots, "fallback_exact": fallback,
            "base_logits_sha256": digest(base_logits.numpy().tobytes())}


def loss_table(model, values, width):
    import torch
    from torch.nn import functional as func
    from runtime_s17 import deadline

    result = []
    with torch.inference_mode():
        for start in range(0, len(values), 32):
            if start % 512 == 0:
                deadline()
            windows = torch.from_numpy(values[start:start + 32].astype(np.int64))
            logits = model(windows[:, :-1])[:, width - 1:, :]
            target = windows[:, width:]
            nll = func.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            result.append(nll.double().sum(1).numpy())
    return np.concatenate(result)


def collect_losses(sets, cfg, switcher):
    result = {name: [] for name in sets}
    for domain in cfg["domains"]:
        model = switcher.switch(domain)
        for name, episodes in sets.items():
            result[name].append(loss_table(model, episodes.values, cfg["prefix_bytes"]))
    return {name: np.stack(parts, axis=1) for name, parts in result.items()}


def predict(router, values):
    started = monotonic_ns()
    predictions = [router.predict(row[:router.width].tobytes()) for row in values]
    labels, confidence = zip(*predictions, strict=True)
    return (np.asarray(labels), np.asarray(confidence)), (monotonic_ns() - started) / 1e9


def apply_threshold(predictions, threshold):
    labels, confidence = predictions
    abstained = confidence * 1000 < threshold
    return np.where(abstained, 0, labels), abstained


def selected_losses(table, routes):
    return table[np.arange(len(routes)), routes]


def threshold_search(cfg, episodes, loss, predictions):
    """Lock a family-wide threshold with the WT cap on all three donor seeds."""
    paired_thresholds, seeds = {}, cfg["seeds"]
    size = episodes.values.shape[1] - cfg["prefix_bytes"]
    by_domain = [episodes.domains == i for i in range(4)]
    for family in FAMILIES:
        candidates = []
        for threshold in cfg["thresholds_per_mille"]:
            scores = {}
            for seed in seeds:
                route, abstained = apply_threshold(predictions[seed][family], threshold)
                terms = selected_losses(loss[seed], route)
                bpb = [float(terms[mask].mean() / (size * LOG2)) for mask in by_domain]
                error = [float(((route[mask] != i) & (route[mask] != 0)).mean())
                         for i, mask in enumerate(by_domain)]
                wt_loss = float((terms[by_domain[0]] - loss[seed][by_domain[0], 0]).mean() / (size * LOG2))
                scores[str(seed)] = {
                    "bits_per_byte": bpb, "wrong_applied_fraction": error,
                    "wt_delta_bpb": wt_loss, "abstain_fraction": float(abstained.mean()),
                }
            macro = float(np.mean([s["bits_per_byte"] for s in scores.values()]))
            wrong = float(np.mean([s["wrong_applied_fraction"] for s in scores.values()]))
            eligible = all(s["wt_delta_bpb"] <= cfg["wt_max_loss_bpb"] for s in scores.values())
            candidates.append({"threshold_per_mille": threshold, "eligible": eligible,
                               "objective": macro + cfg["misroute_cost_bpb"] * wrong,
                               "macro_bpb": macro, "wrong_applied_macro": wrong, "by_seed": scores})
        winner = min((c for c in candidates if c["eligible"]),
                     key=lambda c: (c["objective"], -c["threshold_per_mille"]))
        paired_thresholds[family] = {"selected": winner, "candidates": candidates}

    best_constant = {}
    for route in range(1, 4):
        best_constant[cfg["domains"][route]] = float(np.mean(
            [loss[seed][mask, route].mean() / (size * LOG2) for seed in seeds for mask in by_domain]))
    return paired_thresholds, min(best_constant, key=best_constant.get), best_constant


def mode_names(cfg):
    return ("base", *(f"constant_{domain}" for domain in cfg["domains"][1:]),
            "constant_dev", "random", "oracle_domain", "auto_logistic", "auto_bigram_nb")


def policy_routes(episodes, cfg, constant, predictions, thresholds, scenario):
    truth = episodes.domains
    none = np.zeros(len(truth), dtype=bool)
    result = {"base": (np.zeros(len(truth), dtype=np.int64), none)}
    for code, domain in enumerate(cfg["domains"][1:], start=1):
        result[f"constant_{domain}"] = np.full(len(truth), code), none
    result["constant_dev"] = result[f"constant_{constant}"]
    salt = ("pure", "stress", "unknown").index(scenario)
    rng = np.random.default_rng(np.random.SeedSequence([cfg["random_seed"], salt]))
    result["random"] = rng.integers(4, size=len(truth)), none
    result["oracle_domain"] = np.where(truth == UNKNOWN, 0, truth), none
    for family in FAMILIES:
        result[f"auto_{family}"] = apply_threshold(predictions[family], thresholds[family])
    return result


def quality(episodes, routes, abstained, terms, cfg):
    width = episodes.values.shape[1] - cfg["prefix_bytes"]
    docs = []
    if not len(terms):
        raise ValueError("No C scoring episodes")
    buckets = np.bincount(episodes.owners, weights=terms, minlength=len(episodes.documents))
    counts = np.bincount(episodes.owners, minlength=len(episodes.documents))
    for (doc, group), count, score in zip(episodes.documents, counts, buckets, strict=True):
        if count:
            docs.append({"document_sha256": doc, "group_sha256": group,
                         "target_bytes": int(count) * width, "nll_sum": float(score)})
    nll, targets = fsum(row["nll_sum"] for row in docs), len(terms) * width
    truth = episodes.domains
    confusion = np.bincount(truth * 4 + routes, minlength=20).reshape(5, 4)
    abstain_rows = np.bincount(truth[abstained], minlength=5)
    wrong = (routes != truth) & (routes != 0)
    return {
        "documents": docs, "nll_sum": nll, "target_bytes": targets, "bits_per_byte": nll / (targets * LOG2),
        "episodes": len(terms), "applied_patch": int((routes != 0).sum()),
        "abstained": int(abstained.sum()), "abstain_fraction": float(abstained.mean()),
        "non_abstain_coverage": float((~abstained).mean()), "wrong_patch_applications": int(wrong.sum()),
        "wrong_patch_applications_wt": int(((truth == 0) & (routes != 0)).sum()),
        "wrong_patch_applications_unknown": int(((truth == UNKNOWN) & (routes != 0)).sum()),
        "confusion_rows_wt_pg_sql_pg_ops_brown_unknown": confusion.tolist(),
        "abstained_by_true_domain_wt_pg_sql_pg_ops_brown_unknown": abstain_rows.tolist(),
    }


def summarize_seed(sets, tables, predictions, cfg, best_constant, thresholds):
    scored = {}
    for scenario, episodes in sets.items():
        modes = policy_routes(episodes, cfg, best_constant, predictions[scenario], thresholds, scenario)
        views = {{"pure": "mixture_pooled", "stress": "stress_all", "unknown": "unknown"}[scenario]:
                 np.ones(len(episodes.values), dtype=bool)}
        if scenario == "pure":
            views.update({domain: episodes.domains == code for code, domain in enumerate(cfg["domains"])})
        elif scenario == "stress":
            views.update({f"stress_phase_{phase}": episodes.phases == phase for phase in range(3)})
            views.update({f"stress_{domain}": episodes.domains == code
                          for code, domain in enumerate(cfg["domains"])})
        for mode, (route, abstained) in modes.items():
            terms = selected_losses(tables[scenario], route)
            for name, mask in views.items():
                scored[name, mode] = quality(episodes.select(mask), route[mask], abstained[mask], terms[mask], cfg)
    return scored


def causal_invariants(router, episodes):
    """Challenge both the feature boundary and the decision on retained real episodes."""
    rng = np.random.default_rng(193196)
    signatures = []
    for row, truth in zip(episodes.values[::max(1, len(episodes.values) // 64)][:64],
                          episodes.domains[::max(1, len(episodes.values) // 64)][:64], strict=True):
        raw = row.tobytes()
        width = router.width
        moved = rng.permutation(row[width:]).tobytes()
        relabeled = (int(truth) + 1) % 4
        objects = ((raw, truth), (raw[:width] + moved, relabeled), (raw[:width], None))
        results = [router.choose(observed[:width]) for observed, ignored_label in objects]
        if any(result != results[0] for result in results):
            raise ValueError("The C decision depends on concealed bytes or a label")
        signatures.append(results[0])
    for invalid in (episodes.values[0].tobytes(), {"prefix": b"a" * router.width, "domain": 1}):
        try:
            router.choose(invalid)
        except ValueError:
            continue
        raise ValueError("C router accepted a non-prefix input")
    return {"checked_prefixes": len(signatures), "same_route_and_abstention": True,
            "suffix_shuffled": True, "suffix_truncated": True,
            "labels_reassigned_or_removed": True, "direct_oversized_and_metadata_input_rejected": True,
            "decisions_sha256": digest(repr(signatures).encode("ascii"))}


def benchmark_online(episodes, cfg, family, router, switcher, table):
    """Pay actual sequential router calls and in-place route switches before revealing targets."""
    import torch
    from torch.nn import functional as func
    from runtime_s17 import deadline

    width = cfg["prefix_bytes"]
    prefix = episodes.values[0, :width].tobytes()
    active = 0
    model = switcher.switch(cfg["domains"][active])
    route_ns, switch_ns, forward_ns, io_ns, switches, abstentions = 0, 0, 0, 0, 0, 0
    actual_routes, actual_terms = [], []
    start = monotonic_ns()
    with torch.inference_mode():
        for index, row in enumerate(episodes.values):
            if index % 128 == 0:
                deadline()
            reading = monotonic_ns()
            if row[:width].tobytes() != prefix:
                raise ValueError("C benchmark failed causal stream continuity")
            io_ns += monotonic_ns() - reading
            choose = monotonic_ns()
            route, abstained = (0, False) if family == "base" else router.choose(prefix)
            route_ns += monotonic_ns() - choose
            if route != active:
                now = monotonic_ns()
                model = switcher.switch(cfg["domains"][route])
                switch_ns += monotonic_ns() - now
                switches += 1
                active = route
            reading = monotonic_ns()
            revealed = row[width:].tobytes()
            chunk = np.frombuffer(prefix + revealed, dtype=np.uint8).astype(np.int64)
            values = torch.from_numpy(chunk).unsqueeze(0)
            prefix = revealed[-width:]
            io_ns += monotonic_ns() - reading
            now = monotonic_ns()
            logits = model(values[:, :-1])[:, width - 1:, :]
            loss = func.cross_entropy(logits.transpose(1, 2), values[:, width:], reduction="none")
            actual_terms.append(float(loss.double().sum()))
            forward_ns += monotonic_ns() - now
            actual_routes.append(route)
            abstentions += int(abstained)
    elapsed = (monotonic_ns() - start) / 1e9
    actual_routes = np.array(actual_routes)
    paired = selected_losses(table, actual_routes)
    max_diff = float(np.max(np.abs(paired - actual_terms)))
    if max_diff > 0.0001:
        raise ValueError(f"C online scoring diverged from batched causal scoring: {max_diff}")
    if router is not None:
        predicted, _ = predict(router, episodes.values)
        expected, _ = apply_threshold(predicted, router.threshold_milli)
        if not np.array_equal(expected, actual_routes):
            raise ValueError("C online route diverged from the batched causal route")
    return {
        "episodes": len(actual_routes), "target_bytes": len(actual_routes) * (episodes.values.shape[1] - width),
        "elapsed_seconds": elapsed, "prefix_access_and_input_seconds": io_ns / 1e9,
        "decision_seconds": route_ns / 1e9, "switch_seconds": switch_ns / 1e9,
        "forward_cross_entropy_seconds": forward_ns / 1e9,
        "switches": switches, "abstained": abstentions, "max_window_nll_diff_vs_batched": max_diff,
    }


def stress_costs(seed, scratch, router_raw, cfg, episodes, table):
    from b_codec import AddressSwitcher, load_route
    from c_router import decode

    start = monotonic_ns()
    original = load_route(B_PATCHES, seed, "wt", scratch)
    base_seconds = (monotonic_ns() - start) / 1e9
    del original
    base, patches, ledger = bundles(seed, scratch)
    start = monotonic_ns()
    switcher = AddressSwitcher(base, patches)
    materialize = (monotonic_ns() - start) / 1e9
    cache = {route: sum(t.element_size() * t.numel() for t in tensors)
             for route, tensors in switcher.weights.items()}
    router_cost = {}
    model_bundle_bytes = len(base) + sum(map(len, patches.values()))
    for family, path in router_raw.items():
        started = monotonic_ns()
        raw = path.read_bytes()
        read = (monotonic_ns() - started) / 1e9
        started = monotonic_ns()
        router = decode(raw, cfg, family)
        parse = (monotonic_ns() - started) / 1e9
        router_cost[family] = {
            "router_file_bytes": len(raw), "router_read_seconds": read, "router_decode_seconds": parse,
            "router_coefficient_ram_bytes": router.weights.nbytes + router.bias.nbytes,
            "cold_application_seconds": ledger["verified_manifest_and_payload_read_seconds"] + materialize + read + parse,
            "base_and_patches_and_router_bytes": model_bundle_bytes + len(raw),
            "including_read_b_manifest_bytes": model_bundle_bytes + len(raw) + ledger["manifest_file_bytes"],
            "online_stress": benchmark_online(episodes, cfg, family, router, switcher, table),
        }
    baseline = benchmark_online(episodes, cfg, "base", None, switcher, table)
    return {**ledger, "cold_base_seconds": base_seconds, "materialize_all_routes_seconds": materialize,
            "switch_cache_by_route_bytes": cache, "switch_cache_total_bytes": sum(cache.values()),
            "online_base_stress": baseline, "families": router_cost}
