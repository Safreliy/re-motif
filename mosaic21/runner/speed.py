"""Profile-matched CUDA speed with one frozen prefix per ABBA queue slot."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run


LENGTHS = (256, 2048, 8192)
STEPS = 256
EOS = frozenset((248044, 248046))


def pick_prefixes(path, tok, count):
    selected, groups, source_hashes = [], set(), set()
    with path.open(encoding='utf-8-sig') as stream:
        for line in stream:
            doc = json.loads(line)
            if doc['split'] != 'train' or hashlib.sha256(doc['text'].encode()).hexdigest() != doc['sha256']:
                raise ValueError(f"open source verification: {doc['id']}")
            group = doc['source']
            source_hash = doc['source_sha256']
            if not isinstance(group, str) or not re.fullmatch('[0-9a-f]{64}', source_hash):
                raise ValueError(f"open source identity: {doc['id']}")
            if group in groups or source_hash in source_hashes:
                continue
            tokens = tok.encode(doc['text'], add_special_tokens=False).ids
            if len(tokens) < max(LENGTHS):
                continue
            groups.add(group)
            source_hashes.add(source_hash)
            selected.append(dict(id=doc['id'], group=group, source_sha256=source_hash,
                                 document_sha256=doc['sha256'],
                                 tokens=tokens[:max(LENGTHS)]))
            if len(selected) == count:
                return selected
    raise ValueError(f'insufficient genuinely distinct open sources: need {count}, found {len(selected)}')


def percentile(values, proportion):
    order = sorted(values)
    position = (len(order) - 1) * proportion
    base = int(position)
    increment = order[min(base + 1, len(order) - 1)] - order[base]
    return order[base] + increment * (position - base)


def fixed(bench, model, head, torch, seq):
    """Emit the first token, then exactly 256 measured cache updates."""
    event = [torch.cuda.Event(enable_timing=True) for _ in range(STEPS + 1)]
    for marker in event:
        marker.record()
    torch.cuda.synchronize()
    ids = torch.tensor([seq], device='cuda')
    torch.cuda.reset_peak_memory_stats()
    before = bench.telemetry()
    cache = None
    start = bench.now()
    for chunk in ids.split(256, dim=1):
        output = model(input_ids=chunk, cache=cache, use_cache=True)
        cache = output.cache
    prefill = bench.now() - start
    token = head(output.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
    first = bench.now()
    tokens = [token]
    event[0].record()
    for i in range(STEPS):
        output = model(input_ids=token, cache=cache, use_cache=True)
        cache = output.cache
        token = head(output.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
        tokens.append(token)
        event[i + 1].record()
    end = bench.now()
    after = bench.telemetry()
    if int(cache.get_seq_length()) != len(seq) + STEPS:
        raise ValueError('fixed decode cache sequence length')
    latency = [event[i].elapsed_time(event[i + 1]) for i in range(STEPS)]
    return dict(prefill_s=prefill, ttft_s=first-start, decode_s=end-first, decode_tps=STEPS/(end-first),
                p50_step_ms=statistics.median(latency), p95_step_ms=percentile(latency, .95),
                step_ms=latency, tokens=torch.cat(tokens, dim=1)[0].tolist(),
                kv=bench.cache_bytes(cache), before=before, after=after)


def plan_cpu(args):
    from tokenizers import Tokenizer
    if run.sha(args.tokenizer) != args.tokenizer_sha:
        raise ValueError('tokenizer SHA')
    if run.sha(args.corpus) != args.corpus_sha:
        raise ValueError('external open corpus SHA')
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    prefixes = pick_prefixes(args.corpus, tok, args.count)
    cases = []
    for index, row in enumerate(prefixes):
        arms = (['dp6', 'shared2001', 'shared2001', 'dp6'] if index % 2
                else ['shared2001', 'dp6', 'dp6', 'shared2001'])
        cases.append({
            **row, 'id': str(row['id']), 'length_token_sha256': {length: run.token_sha(row['tokens'][:length])
                                                                for length in LENGTHS},
            'arms': arms,
        })
    if args.output.exists():
        raise FileExistsError(args.output)
    run.atomic_row(args.output, dict(
        id='RUN-03', protocol_sha256=args.protocol_sha, corpus_sha256=args.corpus_sha,
        tokenizer_sha256=args.tokenizer_sha, start_utc=time.time(), fixed_decode_steps=STEPS,
        lengths=LENGTHS, per_prefix=cases, runner_sha256=run.sha(Path(__file__).with_name('run.py')),
        speed_sha256=run.sha(Path(__file__)),
    ))
    print(run.sha(args.output))


def probe(args, remaining):
    sys.argv[1:] = ['speed', *remaining]
    options = run.parse()
    plan = json.loads(run.read_checked(run.local_payload(args.plan, options.workspace.resolve()), args.plan_sha))
    if plan['speed_sha256'] != run.sha(Path(__file__)) or plan['runner_sha256'] != run.sha(Path(run.__file__)):
        raise ValueError('speed plan runner SHA')
    if plan['fixed_decode_steps'] != STEPS or plan['lengths'] != list(LENGTHS):
        raise ValueError('plan length/decode')
    row = plan['per_prefix'][args.prefix]
    if row['arms'][args.slot] != options.arm:
        raise ValueError('arm does not match ABBA slot')

    def measured(bench, model, head, tok, torch, model_root, count, steps, emit):
        if run.sha(model_root / 'model/tokenizer.json') != plan['tokenizer_sha256']:
            raise ValueError('speed-tokenizer binding')
        for length in LENGTHS:
            seq = row['tokens'][:length]
            token_digest = run.token_sha(seq)
            if len(seq) != length or token_digest != row['length_token_sha256'][str(length)]:
                raise ValueError('speed token boundary')
            torch.cuda.empty_cache()
            ids = torch.tensor([seq], device='cuda')
            prefix = dict(id=row['id'], group=row['group'], source_sha256=row['source_sha256'], context=length,
                          token_sha256=token_digest, arm=options.arm, slot=args.slot, plan_sha256=args.plan_sha)
            emit('warmup', prefix=prefix, metrics=bench.bench(model, head, ids, 4, 256))
            del ids
            emit('speed_row', prefix=prefix, metrics=fixed(bench, model, head, torch, seq))
            real = run.generate(bench, model, head, tok, torch, {'max_new_tokens': STEPS}, seq, EOS)
            emit('real_generation', prefix=prefix, metrics=real)

    run.speed = measured
    run.main(options)


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = cli.add_subparsers(dest='mode', required=True)
    seal = modes.add_parser('plan')
    seal.add_argument('--corpus', type=Path, required=True)
    seal.add_argument('--corpus-sha', required=True)
    seal.add_argument('--tokenizer', type=Path, required=True)
    seal.add_argument('--tokenizer-sha', required=True)
    seal.add_argument('--protocol-sha', required=True)
    seal.add_argument('--count', type=int, choices=range(3, 13), default=3)
    seal.add_argument('--output', type=Path, required=True)
    measure = modes.add_parser('probe', allow_abbrev=False)
    measure.add_argument('--plan', type=Path, required=True)
    measure.add_argument('--plan-sha', required=True)
    measure.add_argument('--prefix', type=int, required=True)
    measure.add_argument('--slot', type=int, choices=range(4), required=True)
    args, remaining = cli.parse_known_args()
    if args.mode == 'plan':
        if remaining:
            cli.error('unexpected plan arguments')
        plan_cpu(args)
    else:
        if args.prefix < 0:
            cli.error('prefix index must be nonnegative')
        if remaining and remaining[0] == '--':
            remaining = remaining[1:]
        probe(args, remaining)


if __name__ == '__main__':
    main()
