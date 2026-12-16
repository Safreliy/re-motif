"""Measure sibling specialization with frozen weights on dev only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

if __package__:
    from .lineage import summarize
else:
    from lineage import summarize


@torch.no_grad()
def probe(model, history, evaluate):
    """Retie in both directions and exchange the surviving siblings' roles."""
    routes = model.ffn.routes
    original = routes.clone()
    if routes.tolist() != history["final_routes"]:
        raise ValueError("checkpoint and trace disagree")
    names = history["final_ids"]
    baseline = evaluate(model)
    avg = baseline["nll_sum"]/baseline["n_tokens"]
    results = []
    try:
        for e in history["events"]:
            if e["op"] != "split":
                continue
            a, b = e["src"], e["dst"]
            if names[a] != e["parent_ids"][0] or names[b] != e["child_id"]:
                continue
            pair = dict(step=e["step"], parent=names[a], clone=names[b], src=a, dst=b,
                        median_cos=e["median_cos"], negative_steps=e["negative_steps"])
            bank = model.ffn.bank
            wa, wb = [torch.cat([p[i].float().flatten() for p in (bank.up, bank.down)])
                      for i in (a, b)]
            pair["weight_cos"] = torch.cosine_similarity(wa, wb, dim=0).item()
            pair["relative_distance"] = ((wa-wb).norm()/wa.norm().clamp_min(1e-12)).item()
            for name, x, y in (("parent_only", a, a), ("clone_only", b, b), ("swap", b, a)):
                routes.copy_(original)
                routes[original == a] = x
                routes[original == b] = y
                outcome = evaluate(model)
                if outcome["n_tokens"] != baseline["n_tokens"]:
                    raise ValueError("dev token count changed")
                delta = outcome["nll_sum"]/outcome["n_tokens"] - avg
                pair[name] = dict(**outcome, changed_calls=int((routes != original).sum()),
                                  delta_nll=delta, delta_ppl_pct=100*math.expm1(delta))
            pair["best_retie_delta_nll"] = min(pair[key]["delta_nll"]
                                               for key in ("parent_only", "clone_only"))
            results.append(pair)
    finally:
        routes.copy_(original)
    return dict(baseline=baseline, surviving_pairs=results, history=history)


def run(root, data, device, docs):
    from model import Config, Model
    from train import evaluate

    rows = [json.loads(line) for line in (root/"metrics.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    history = summarize(rows)
    cfg = rows[0]["config"]
    state = torch.load(root/"last.pt", map_location="cpu", weights_only=True)
    digest = hashlib.sha256((data/"data.json").read_bytes()).hexdigest()
    if (state["config"] != cfg or state["step"] != cfg["steps"]
            or digest != state["data_sha256"] or digest != rows[0]["data_sha256"]):
        raise ValueError("need matching completed run and data")
    model = Model(Config(**dict(cfg["model"], seed=cfg["seed"])))
    model.load_state_dict(state["model"])
    model.to(device)
    seq = cfg.get("seq", cfg["model"].get("seq", 256))
    result = probe(model, history, lambda m: evaluate(m, data, "dev", cfg["batch"], seq,
                                                       device, False, docs))
    return dict(**result, data_sha256=digest, steps=state["step"], split="dev",
                limit=docs, bf16=False, device=device, torch_version=str(torch.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--docs", type=int, default=8)
    args = parser.parse_args()
    for root in args.runs:
        payload = run(root, args.data, args.device, args.docs)
        out = root/"specialization.json"
        out.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print(out, len(payload["surviving_pairs"]), flush=True)
