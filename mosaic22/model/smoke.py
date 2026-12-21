"""Historical open logit/NLL regression served as one result per input."""
from unittest.mock import patch
from .runtime import bound, read_rows, rooted, token_sha


class OpenSmoke:
    def __init__(self, loaded, inputs, xx):
        from mosaic20.teacher.evaluate import examples
        self.model, self.head, tokenizer, self.bench, binding, spec, self.recipe = loaded
        self.cases = {}
        for stage, count, ref_root in (("dev", 18, inputs), ("tasks_dev", 12, xx / "summaries")):
            source = bound(rooted(xx, f"data/{stage}.jsonl"), binding[f"{stage}_sha256"])
            reference = spec[stage]
            refs = read_rows(rooted(ref_root, reference["file"]), reference["sha256"])
            rows = {r["id"]: r for r in refs}
            cases = dict((doc["id"], (doc, ids)) for doc, ids in examples(source, tokenizer, "dev", None))
            if len(refs) != count or len(rows) != count or not rows.keys() <= cases.keys():
                raise ValueError(f"Invalid historical fixture census: {stage}")
            if stage == "dev" and list(cases) != list(rows):
                raise ValueError("Historical NLL order mismatch")
            if stage == "tasks_dev" and any(
                sum(cases[k][0]["domain"] == domain for k in rows) != 4
                for domain in ("python", "sql", "prose")
            ):
                raise ValueError("Historical B1 domain census")
            for key, expected in rows.items():
                doc, ids = cases[key]
                self.cases[f"{stage}/{key}"] = stage, expected, doc, ids

    def manifest(self):
        return [
            {"case_id": key, "input_sha256": ref["token_sha256"]}
            for key, (_, ref, _, _) in self.cases.items()
        ]

    def run(self, case):
        import torch
        stage, expected, doc, ids = self.cases[case["case_id"]]
        tokens = ids[0].tolist()
        sha256 = token_sha(tokens)
        if sha256 != expected["token_sha256"] or sha256 != case["input_sha256"]:
            raise ValueError("Historical smoke token binding mismatch")
        row = {key: doc[key] for key in ("id", "group", "domain", "split")}
        row.update(model=self.recipe["model"], seed=self.recipe["seed"], input_tokens=len(tokens),
                   token_sha256=sha256)
        with torch.inference_mode(), patch.object(self.bench.hf, "eager_attention_forward", self.bench.head_sliced):
            cuda_ids = ids.cuda()
            hidden = self.model(input_ids=cuda_ids, use_cache=False).last_hidden_state
            if stage == "dev":
                scores = self.bench.score(self.head, hidden[0, :-1], cuda_ids)
                row.update(nll_sum=scores["nll"], targets=scores["targets"])
                delta = abs(row["nll_sum"] - expected["nll_sum"])
                limit = 0.00006103515625
                compare = row.keys() - {"nll_sum"}
            else:
                logits = self.head(hidden[:, -1])[0, [32, 33, 34, 35]].float()
                pred = int(logits.argmax())
                row.update(logits=logits.tolist(), pred=pred, correct=int(pred == doc["answer"]))
                delta = max(abs(a - b) for a, b in zip(row["logits"], expected["logits"], strict=True))
                limit = 0
                compare = row.keys() - {"logits"}
        mismatches = sorted(key for key in compare if row[key] != expected[key])
        return {"stop": "fixed", "tokens": len(tokens), "token_match": not mismatches and delta <= limit,
                "token_sha256": sha256, "stage": stage, "observed": row,
                "field_mismatches": mismatches, "delta": delta, "tolerance": limit}
