"""Series A. Exact block extraction; local and accumulated roundoff."""
import argparse
import json
import time
from pathlib import Path
from contextlib import contextmanager
import torch
from torch.nn import functional as F
from . import triplet

QUERIES = [
    "Как сортировать строки с NULL в конце?", "How does a deadlock arise?",
    "Does inflation reduce my purchasing power?", "За что брокер берёт комиссию?",
    "When does a mutual fund pay out dividends?", "Зачем собирать статистику таблицы?",
    "How do I make an online backup?", "What does a foreign key enforce?"
]
DOCS = [
    "ORDER BY can specify NULLS LAST.", "A deadlock can occur if transactions wait for each other to release locks.",
    "Inflation buys fewer goods with the same amount of money.", "Trading costs can include brokerage commissions.",
    "Dividend distributions depend on the policies of the mutual fund.", "ANALYZE collects statistics for the planner.",
    "You can take a base backup of a running database cluster.", "Foreign keys maintain referential integrity.",
    "Stocks and bonds have different risk profiles.", "History of the central bank.",
    "Tax on capital gains.", "A database is a collection of schemas.",
    "The SQL standard defines several levels of isolation.", "The command immediately terminates the session.",
    "Long-term investment accounts.", "An emergency fund needs to be liquid."
]


def extract(layer, width, grouping):
    a, b, c = triplet(layer)
    if grouping == 'contiguous':
        return [x.split(width) for x in (a, b, c)]
    if grouping != 'activity_norm':
        raise ValueError(grouping)
    # Weight proxy for response magnitude; fit-dependent grouping is in B.
    order = (a.float().norm(dim=1)*c.float().norm(dim=1)).argsort(stable=True)
    return [x[order].split(width) for x in (a, b, c)]


def evaluate_block_sum(layer, x, width, grouping):
    # Accumulate f_S in FP32 even when the individual calls are FP16.
    y = torch.zeros_like(x, dtype=torch.float32)
    for a, b, c in zip(*extract(layer, width, grouping)):
        y.add_(F.linear(layer.intermediate.intermediate_act_fn(F.linear(x, a, b)), c.T))
    return layer.output.LayerNorm(y.add_(layer.output.dense.bias).to(x.dtype) + x)


@contextmanager
def split(model, width, grouping, errors):
    if model.training:
        raise ValueError('requires eval()')
    def build(layer, original):
        def forward(x):
            ref = original(x)
            y = evaluate_block_sum(layer, x, width, grouping)
            delta = y.float() - ref.float()
            errors.append(torch.stack([delta.abs().amax(), delta.square().mean().sqrt()]))
            return y
        return forward
    layers = model.encoder.layer
    originals = [l.feed_forward_chunk for l in layers]
    try:
        for layer, orig in zip(layers, originals):
            layer.feed_forward_chunk = build(layer, orig)
        yield
    finally:
        for layer, orig in zip(layers, originals):
            layer.feed_forward_chunk = orig


@torch.inference_mode()
def verify(model, batch, nqueries):
    def run():
        return F.normalize(model(**batch).last_hidden_state[:, 0].float(), dim=-1)

    def score(z):
        s = z[:nqueries] @ z[nqueries:].T
        return s, s.argsort(1, descending=True)

    teacher = run()
    s, rank = score(teacher)
    results = dict(base_scores=s.tolist(), base_rank=rank.tolist(), trials=[])
    for w, grouping in [(32,'contiguous'), (64,'contiguous'), (128,'contiguous'), (64,'activity_norm')]:
        errors = []
        with split(model, w, grouping, errors):
            z = run()
        t, r = score(z)
        assert len(errors) == len(model.encoder.layer)
        results['trials'].append(dict(width=w, grouping=grouping,
            layer_max_rms=torch.stack(errors).tolist(),
            embedding_max=(teacher-z).abs().amax().item(), min_cos=(teacher*z).sum(-1).min().item(),
            score_max=(s-t).abs().amax().item(), rank=r.tolist(), scores=t.tolist(),
            changed_positions=int((rank!=r).sum()), changed_top1=int((rank[:,0]!=r[:,0]).sum())))
    return results


def main():
    from transformers import AutoModel, AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=r'D:\MosaicVIII\bge-m3')
    parser.add_argument('--out', type=Path, default=Path('ab'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision('highest')
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True, weights_only=True,
        dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    batch = tok(QUERIES + DOCS, return_tensors="pt", padding=True, truncation=True, max_length=96).to("cuda")
    for dt in (torch.float32, torch.float16):
        start = time.perf_counter()
        result = verify(model.to(dt), batch, len(QUERIES))
        result.update(seconds=time.perf_counter()-start, dtype=str(dt), queries=QUERIES, docs=DOCS,
                      torch=torch.__version__, shape=list(batch.input_ids.shape))
        (args.out / ('a_'+str(dt)+'.json')).write_text(json.dumps(result, allow_nan=False),encoding='utf8')
        print(dt, result['seconds'], [(x['score_max'],x['changed_top1']) for x in result['trials']], flush=True)


if __name__ == '__main__':
    main()
