"""Disk accounting. Run directly with Python, no PyTorch imports required."""
import argparse
import json
from pathlib import Path

MIXES = ((1, 0), (0, 1), (1, 1), (5, 5), (50, 50))


def scenarios(data):
    """Return byte ledgers. Diagnostic probes, ranks and raw corpus are not serving files."""
    base = data["base"]
    tok = data["tokenizer"]
    for pg, fiqa in MIXES:
        n = pg+fiqa
        def combined(d):
            return pg*d["pg"] + fiqa*d["fiqa"]
        index = combined(data["index"])

        def record(name, query, maps=0, extra=0, recipe=0, private=0):
            if not 0 <= private <= maps:
                raise ValueError("Private bytes are included in the domain files")
            model = query + maps + extra + recipe
            return dict(pg=pg, fiqa=fiqa, n=n, projected=n>2, name=name,
                        shared_encoder=query, shared_recipe=recipe, domain_files=maps,
                        private_inside_files=private, extra_doc_encoder=extra, tokenizer=tok,
                        all_model_files=model, index=index, total=model+tok+index)

        yield record("bge", base)
        for method, files in data["maps"].items():
            private = combined(data["private"][method]) if method in data["private"] else 0
            yield record(method, base, combined(files), private=private)
        for name, model in data["standalone"].items():
            yield record(name+".fixed_read_only", model)
            yield record(name+".fixed_with_ingest", model, extra=base)
        for name, size in data.get("masks", {}).items():
            yield record(name+".from_base", base, recipe=size)
        for name, variant in data.get("combinations", {}).items():
            yield record(name, base, combined(variant["maps"]), recipe=variant["shared_recipe"],
                         private=combined(variant["private"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf8"))
    args.out.write_text(json.dumps(list(scenarios(data)), indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
