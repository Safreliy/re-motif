"""Tokenize prompt-only inputs and seal a manifest without loading model weights."""

import argparse
import importlib.metadata
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import atomic_row, jsonl, read_checked, sha, token_sha


TOKENIZER = 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e'
CONFIG = {
    'generation_config.json': 'fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc',
    'config.json': 'fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f',
    'tokenizer_config.json': '905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15',
}
EOS = [248046, 248044]
BUDGET = {'sql': 128, 'python': 64, 'documents': 64}


def prepare(args):
    source = jsonl(args.source.read_bytes())
    selection = []
    counts = dict.fromkeys(BUDGET, 0)
    for row in source:
        domain = row['domain']
        if counts[domain] == args.per_domain:
            continue
        selection.append(row)
        counts[domain] += 1
    if set(counts.values()) != {args.per_domain}:
        raise ValueError(f'insufficient balanced task supply: {counts}')
    if set(args.output_dir.iterdir()):
        raise ValueError('prepare requires an empty output directory')
    prompts = ['id', 'domain', 'source', 'family', 'source_sha256', 'text_sha256', 'prompt']
    references = ['id', 'domain', 'source', 'family', 'source_sha256', 'reference']
    for name, columns in (('prompt-draft.jsonl', prompts), ('references.jsonl', references)):
        with (args.output_dir / name).open('x', encoding='utf-8', newline='\n') as stream:
            for task in selection:
                row = {key: task[key] for key in columns}
                print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
    artifacts = dict(
        split=args.split,
        reference_sha256=sha(args.output_dir / 'references.jsonl'),
        prompt_draft_sha256=sha(args.output_dir / 'prompt-draft.jsonl'),
        fixtures_sha256={path.name: sha(path) for path in sorted(args.fixtures.glob('*.sqlite'))},
        scorer_sha256=sha(Path(__file__).with_name('score.py')),
        source_rows_sha256=sha(args.source),
        domain_counts=counts,
    )
    atomic_row(args.output_dir / 'draft-binding.json', artifacts)


def tokenize(args):
    from tokenizers import Tokenizer

    if importlib.metadata.version('tokenizers') != '0.23.3':
        raise ValueError('replay requires tokenizers 0.23.3')
    if sha(args.tokenizer) != TOKENIZER:
        raise ValueError('tokenizer SHA')
    draft = json.loads(read_checked(args.draft_binding, args.draft_sha))
    tasks = jsonl(read_checked(args.prompt_draft, draft['prompt_draft_sha256']))
    config = json.loads(read_checked(args.model / 'generation_config.json', CONFIG['generation_config.json']))
    for name, expected in CONFIG.items():
        read_checked(args.model / name, expected)
    if config['eos_token_id'] != EOS:
        raise ValueError('EOS configuration mismatch')
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    if [tok.token_to_id(label) for label in ('<|im_end|>', '<|endoftext|>')] != EOS:
        raise ValueError('EOS token ID mismatch')
    if any('reference' in row for row in tasks):
        raise ValueError('prompt-only payload contains scoring data')
    for row in tasks:
        tokens = tok.encode(row['prompt'], add_special_tokens=False).ids
        if row.get('kind') == 'NLL':
            if draft['split'] == 'held-out' and (not draft.get('ppl_corpus_sha256') or not 40 <= len(tokens) <= 256):
                raise ValueError(f"independent NLL source or token-length check: {row['id']}")
            tokens = tokens[:256]
        if not 2 <= len(tokens) <= 2048:
            raise ValueError(f"prompt length: {row['id']}")
        row.update(token_sha256=token_sha(tokens), input_tokens=len(tokens), max_new_tokens=BUDGET[row['domain']])
    if len(tasks) != len({row['id'] for row in tasks}):
        raise ValueError('task ID duplicate')
    with args.output_prompts.open('x', encoding='utf-8', newline='\n') as stream:
        for row in tasks:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True), file=stream)
    if args.output_manifest.exists():
        raise FileExistsError(args.output_manifest)
    admitted = dict(
        **draft,
        id=args.id,
        protocol_sha256=args.protocol_sha,
        prompt_file=args.prompt_relative,
        prompt_sha256=sha(args.output_prompts),
        tokenizer_sha256=TOKENIZER,
        tokenizer_version=importlib.metadata.version('tokenizers'),
        model_configs_sha256=CONFIG,
        eos_ids=EOS,
        runner_sha256=args.runner_sha,
        task_timeout_seconds=args.task_timeout_seconds,
        arms=list(args.recipetags),
        arm_recipe_sha256=dict(args.recipetags),
        task_ids=[row['id'] for row in tasks],
        token_sha256s=[row['token_sha256'] for row in tasks],
    )
    atomic_row(args.output_manifest, admitted)
    print(f'{sha(args.output_manifest)}  {args.output_manifest.name}')
    print(f'{admitted["prompt_sha256"]}  {args.output_prompts.name}')


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest='mode', required=True)
    split = modes.add_parser('prepare')
    split.add_argument('--split', choices=('open', 'held-out'), required=True)
    split.add_argument('--per-domain', type=int, choices=range(1, 101), metavar='1–100', required=True)
    split.add_argument('--source', type=Path, required=True)
    split.add_argument('--fixtures', type=Path, required=True)
    split.add_argument('--output-dir', type=Path, required=True)
    tok = modes.add_parser('tokenize')
    tok.add_argument('--model', type=Path, required=True)
    tok.add_argument('--tokenizer', type=Path, required=True)
    tok.add_argument('--draft-binding', type=Path, required=True)
    tok.add_argument('--draft-sha', required=True)
    tok.add_argument('--prompt-draft', type=Path, required=True)
    tok.add_argument('--protocol-sha', required=True)
    tok.add_argument('--runner-sha', required=True)
    tok.add_argument('--task-timeout-seconds', type=int, default=180)
    tok.add_argument('--id', required=True)
    tok.add_argument('--arm', dest='recipetags', nargs=2, metavar=('ARM', 'RECIPE_SHA256'), action='append', required=True)
    tok.add_argument('--prompt-relative', required=True)
    tok.add_argument('--output-prompts', type=Path, required=True)
    tok.add_argument('--output-manifest', type=Path, required=True)
    args = cli.parse_args()
    if args.mode == 'tokenize':
        arms = args.recipetags
        args.recipetags = dict(arms)
        if len(arms) != len(args.recipetags):
            cli.error('duplicate model arm')
    return args


if __name__ == '__main__':
    args = parse()
    (prepare if args.mode == 'prepare' else tokenize)(args)
