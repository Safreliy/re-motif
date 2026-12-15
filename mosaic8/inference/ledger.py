"""Deployment budget from actual seed 81 maps, seed 17 mask and index metadata."""
import json
from pathlib import Path

if __package__:
    from .storage import MIXES
else:
    from storage import MIXES

ROOT = Path(__file__).parent / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def ledger(root=ROOT):
    files = read(root / "selected-files.json")
    sources = read(root / "bge-files.json")
    base = sum(sources[k] for k in ("config.json", "pytorch_model.bin"))
    tok = sum(sources.values()) - base
    dense = read(root / "d8b/s17.L48/fp16.json")
    fast = read(root / "d8b/s17.L48/adaptivekd-43.75.json")
    # FP16 domain values inside each serialized map, excluding routing and metadata.
    corrections = {"control": (4*128*2, 12*(4096+3*1024)*2),
                   "address": (4*128*2, 24*(4096+3*1024)*2),
                   "lora": (4*4*2*(1024+4096)*2, 12*4*2*(1024+4096)*2)}
    for pg, fiqa in MIXES:
        n = pg + fiqa
        index = sum(k*dense["fixed"][d+".dev"]["index_bytes"]
                    for k, d in ((pg, "pg"), (fiqa, "fiqa")))

        # Retained by train.maps.apply_map for reversible switching, outside state_dict.
        # PG replaces W_out only. FiQA axes replaces both matrices and biases.
        # LoRA keeps original output bias, so it costs one bias less per layer.
        reversible = {"control": (4*4096*1024*2, 12*dense["large"]["ffn_linear_bytes"]//24),
                      "address": (4*4096*1024*2, dense["large"]["ffn_linear_bytes"]),
                      "lora": tuple(d*(dense["large"]["ffn_linear_bytes"]//24-2048) for d in (4,12))}

        def entry(name, role=None, use_mask=False, standalone=False, ingest=True):
            maps = private = 0
            if role:
                pair = files[role]
                maps = pg*pair["pg"]["bytes"] + fiqa*pair["fiqa"]["bytes"]
                a, b = corrections[role]
                private = pg*a + fiqa*b
                if private > maps:
                    raise ValueError(f"Check map dimensions: {role}")
            mask = fast["recipe"]["bytes"] if use_mask else 0
            encoder = read(root/"ddeploy/bias.json")["export"]["bytes"] if standalone else base
            extra = base if standalone and ingest else 0
            model = encoder+extra+mask+maps
            active = (fast if standalone or use_mask else dense)["large"]
            # One active baked model. BGE can be reloaded for indexing or kept for concurrent use.
            weights = active["state_bytes"]
            extra_gpu = dense["large"]["state_bytes"] if ingest and name != "BGE" else 0
            backup = {}
            if role and not use_mask:
                backup = {d: b for d,b,k in zip(("pg","fiqa"), reversible[role], (pg,fiqa)) if k}
            return dict(reversible_extra_weights=backup, n=n, pg=pg, fiqa=fiqa, projected=n>2, name=name,
                        shared_encoder=encoder, extra_doc_encoder=extra,
                        domain_files=maps, corrections_inside_files=private,
                        shared_recipe=mask, all_model_files=model, tokenizer=tok,
                        index=index, total=model+tok+index,
                        active_weights=weights, ffn_inside_active=active["ffn_linear_bytes"],
                        concurrent_doc_and_query_weights=weights+extra_gpu if ingest else None,
                        fully_replicated_query_weights=weights*(n if role else 1))
        yield entry("BGE")
        yield entry("CLI", "control")
        yield entry("C/E", "address")
        yield entry("LoRA", "lora")
        yield entry("D.recipe", use_mask=True)
        yield entry("C/E+D", "address", use_mask=True)
        if (root/"ddeploy/bias.json").exists():
            yield entry("D.read_only", standalone=True, ingest=False)
            yield entry("D.with_ingest", standalone=True)


if __name__ == "__main__":
    (ROOT/"ledger.json").write_text(json.dumps(list(ledger()), indent=2)+"\n", encoding="utf8")
