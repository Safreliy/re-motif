"""XXI inference entry point. Working directory and all writes belong to XXI."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
from unittest.mock import patch


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'SHA256 mismatch: {path}')
    return data


def jsonl(data):
    return [json.loads(line) for line in data.decode('utf-8-sig').splitlines() if line]


def token_sha(ids):
    raw = struct.pack(f'<{len(ids)}I', *ids)
    return hashlib.sha256(raw).hexdigest()


def on_root(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'path leaves its assigned root: {relative}')
    return path


def local_payload(path, root):
    return on_root(root, path.resolve())


def atomic_row(path, row):
    raw = (json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + '\n').encode()
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def verify_smoke(actual, expected, key, *, max_delta=0.0):
    fields = ['id', 'group', 'domain', 'split', 'input_tokens', 'token_sha256', 'model', 'seed']
    if key == 'dev':
        fields.append('targets')
        pairs = [(actual['nll_sum'], expected['nll_sum'])]
    else:
        fields.extend(('pred', 'correct'))
        if len(actual['logits']) != 4 or len(expected['logits']) != 4:
            raise ValueError('B1 requires four logits')
        pairs = list(zip(actual['logits'], expected['logits'], strict=True))
    differences = [field for field in fields if actual[field] != expected[field]]
    delta = max(abs(a - b) for a, b in pairs)
    return {'match': not differences and delta <= max_delta, 'fields': differences,
            'maximum_numeric_delta': delta, 'tolerance': max_delta}


def historical_smoke(bench, model, head, tok, torch, old, binding, spec, recipe, references, emit):
    from mosaic20.teacher.evaluate import examples

    data = {'dev': (old / 'data/dev.jsonl', binding['dev_sha256']),
            'tasks_dev': (old / 'data/tasks_dev.jsonl', binding['tasks_dev_sha256'])}
    for key, (path, expected) in data.items():
        read_checked(path, expected)
        ref_root = old / 'summaries' if key == 'tasks_dev' else references
        reference_rows = jsonl(read_checked(on_root(ref_root, spec[key]['file']), spec[key]['sha256']))
        refs = {row['id']: row for row in reference_rows}
        if len(refs) != len(reference_rows) or len(refs) != {'dev': 18, 'tasks_dev': 12}[key]:
            raise ValueError(f'unexpected reference count in {key}')
        available = dict((doc['id'], (doc, ids)) for doc, ids in examples(path, tok, 'dev', None))
        if not refs.keys() <= available.keys() or (key == 'dev' and list(available) != list(refs)):
            raise ValueError(f'{key} ID/order mismatch')
        source_rows = [available[task_id] for task_id in refs]
        if key == 'tasks_dev' and any(sum(doc['domain'] == domain for doc, _ in source_rows) != 4
                                      for domain in ('python', 'sql', 'prose')):
            raise ValueError('B1 reference domains')
        with patch.object(bench.hf, 'eager_attention_forward', bench.head_sliced):
            for doc, input_ids in source_rows:
                ids = input_ids.cuda()
                tokens = input_ids[0].tolist()
                row = {k: doc[k] for k in ('id', 'domain', 'group', 'split')}
                row.update(model=recipe['model'], seed=recipe['seed'], input_tokens=len(tokens),
                           token_sha256=token_sha(tokens))
                if row['token_sha256'] != refs[row['id']]['token_sha256']:
                    raise ValueError(f"token mismatch: {row['id']}")
                hidden = model(input_ids=ids, use_cache=False).last_hidden_state
                if key == 'dev':
                    result = bench.score(head, hidden[0, :-1], ids)
                    row.update(nll_sum=result['nll'], targets=result['targets'])
                else:
                    logits = head(hidden[:, -1])[0, [32, 33, 34, 35]].float()
                    pred = int(logits.argmax())
                    row.update(logits=logits.tolist(), pred=pred, correct=int(pred == doc['answer']))
                # At 256 tokens this accepts at most one FP32 rounding step near the historical total.
                compared = verify_smoke(row, refs[row['id']], key, max_delta=0.00006103515625 if key == 'dev' else 0)
                emit('smoke_row', kind=key, actual=row, expected=refs[row['id']], comparison=compared)
                if not compared['match']:
                    raise ValueError(f"historical CUDA {key} mismatch: {row['id']}")


def speed_inputs(tok, bench, model_root, lengths, count):
    selected, groups = [], set()
    for doc, tokens in bench.docs(tok, model_root / 'prose/data', 'train'):
        if len(tokens) < max(lengths):
            continue
        group = doc.get('group') or doc.get('source') or str(doc['id'])
        if group in groups:
            continue
        selected.append((dict(doc, group=group), tokens))
        groups.add(group)
        if len(selected) == count:
            return selected
    raise ValueError('insufficient open long-prefix groups')


def speed(bench, model, head, tok, torch, model_root, count, steps, emit):
    lengths = (256, 2048, 8192)
    for doc, tokens in speed_inputs(tok, bench, model_root, lengths, count):
        for length in lengths:
            seq = tokens[:length]
            ids = torch.tensor([seq], device='cuda')
            torch.cuda.empty_cache()
            fixed = dict(id=doc['id'], group=doc['group'], source_sha256=doc['sha256'],
                         token_sha256=token_sha(seq), context=length)
            emit('warmup', prefix=fixed, metrics=bench.bench(model, head, ids, 4, 256))
            emit('speed_row', prefix=fixed, metrics=bench.bench(model, head, ids, steps, 256))


def generate(bench, model, head, tok, torch, task, sequence, eos):
    cache = None
    ids = torch.tensor([sequence], device='cuda')
    start = bench.now()
    timeout = task.get('timeout_seconds')
    deadline = None if timeout is None else start + timeout
    for chunk in ids.split(256, dim=1):
        state = model(input_ids=chunk, cache=cache, use_cache=True)
        cache = state.cache
        if deadline is not None and time.perf_counter() >= deadline:
            return dict(text='', output_ids=[], stop='timeout', status='timeout',
                        prefill_s=None, ttft_s=None, elapsed_s=bench.now()-start)
    prefill = bench.now() - start
    next_token = head(state.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
    tokens = [int(next_token.item())]
    ttft = time.perf_counter() - start
    while (tokens[-1] not in eos and len(tokens) < task['max_new_tokens']
           and (deadline is None or time.perf_counter() < deadline)):
        state = model(input_ids=next_token, cache=cache, use_cache=True)
        cache = state.cache
        next_token = head(state.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
        tokens.append(int(next_token.item()))
    elapsed = time.perf_counter()-start
    ended = tokens[-1] in eos
    timed_out = deadline is not None and elapsed >= timeout
    completion = tok.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)
    stop = 'timeout' if timed_out else 'eos' if ended else 'token_limit'
    return dict(text=completion, output_ids=tokens, stop=stop, status='timeout' if timed_out else 'ok',
                prefill_s=prefill, ttft_s=ttft, elapsed_s=elapsed)


def admitted_tasks(args, root, tok):
    manifest = json.loads(read_checked(local_payload(args.manifest, root), args.manifest_sha))
    if manifest['protocol_sha256'] != args.protocol_sha or args.arm not in manifest['arms']:
        raise ValueError('manifest does not bind protocol and selected arm')
    if manifest['arm_recipe_sha256'][args.arm] != args.recipe_sha:
        raise ValueError('manifest does not bind selected recipe')
    if any(type(x) is not int or x < 0 for x in manifest['eos_ids']) or not manifest['eos_ids']:
        raise ValueError('EOS IDs')
    if manifest['runner_sha256'] != sha(Path(__file__)):
        raise ValueError('manifest does not bind the runner')
    path = on_root(root, manifest['prompt_file'])
    tasks = jsonl(read_checked(path, manifest['prompt_sha256']))
    if [task['id'] for task in tasks] != manifest['task_ids'] or len(set(manifest['task_ids'])) != len(tasks):
        raise ValueError('task IDs/order')
    timeout = manifest.get('task_timeout_seconds')
    if manifest['split'] == 'held-out' and (type(timeout) is not int or timeout <= 0):
        raise ValueError('held-out manifest lacks a positive task timeout')
    items = []
    for task in tasks:
        tokens = tok.encode(task['prompt'], add_special_tokens=False).ids
        if manifest.get('purpose') == 'diagnostics' and task.get('kind') == 'NLL':
            tokens = tokens[:256]
        expected_budget = {'sql': 128, 'python': 64, 'documents': 64}[task['domain']]
        if not 2 <= len(tokens) <= 2048 or token_sha(tokens) != task['token_sha256'] or task['max_new_tokens'] != expected_budget:
            raise ValueError(f"task tokenization/budget: {task['id']}")
        items.append((dict(task, timeout_seconds=timeout), tokens))
    return items, frozenset(manifest['eos_ids'])


def main(args):
    workspace = args.workspace.resolve()
    old = args.xx.resolve()
    model_root = args.xix.resolve()
    for path in (workspace, old, model_root):
        if not path.is_dir():
            raise ValueError(f'root missing: {path}')
    if not Path.cwd().resolve().is_relative_to(workspace) or len({workspace, old, model_root}) != 3:
        raise ValueError('CWD must be within a separate XXI root')
    if not sys.dont_write_bytecode or not sys.flags.isolated or any(
        os.environ.get(key) != '1' for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
    ):
        raise ValueError('start with -IB and offline flags')
    for name in ('TMP', 'TEMP', 'HF_HOME', 'TORCH_HOME', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH'):
        if name not in os.environ or not Path(os.environ[name]).resolve().is_relative_to(workspace):
            raise ValueError(f'{name} must be inside XXI')
    inputs = local_payload(args.inputs, workspace)
    binding = json.loads(read_checked(inputs / 'open-binding.json', args.binding_sha))
    for relative, expected in binding['xx_inputs'].items():
        if relative.startswith(('mosaic20/audit/', 'mosaic20/d/lock/', 'data/test')):
            raise ValueError('binding leads to a closed XX artifact')
        if sha(on_root(old, relative)) != expected:
            raise ValueError(f'XX runtime/input SHA mismatch: {relative}')
    tokpath = on_root(model_root, 'model/tokenizer.json')
    if sha(tokpath) != binding['tokenizer_sha256']:
        raise ValueError('tokenizer SHA')
    if args.mode == 'generate':
        recipe_path = local_payload(args.recipe, workspace)
        spec = None
    else:
        spec = binding['profiles'][args.arm]
        args.recipe_sha = spec['sha256']
        recipe_path = on_root(old, spec['recipe'])
    recipe = json.loads(read_checked(recipe_path, args.recipe_sha))
    expected_seed = None if args.arm == 'dp6' else int(args.arm[-4:])
    if recipe['profile'] != 'dd5' or recipe['seed'] != expected_seed:
        raise ValueError('dd5 model/seed binding')
    expected_model = 'dp6_dd5' if expected_seed is None else 'j30_dd5_joint16_' + args.arm[:-4]
    if recipe['model'] != expected_model:
        raise ValueError('dd5 model ID')
    dp_lock = json.loads(read_checked(inputs / 'dp6-signatures.json', args.signatures_sha))
    if 'nonrouted' in recipe and recipe['nonrouted'] != dp_lock['nonrouted']:
        raise ValueError('recipe dd5 dense signatures differ')
    recipe['nonrouted'] = dp_lock['nonrouted']
    for bank in recipe.get('layers', []):
        path = on_root(old, bank['path'])
        if sha(path) != bank['sha256']:
            raise ValueError(f'bank SHA before load: {path}')

    sys.path[:0] = [str(old), str(model_root)]
    import torch
    from tokenizers import Tokenizer
    from mosaic20.d import bench, profile_a

    if Path(bench.__file__).resolve() != on_root(old, 'mosaic20/d/bench.py') or Path(profile_a.__file__).resolve() != on_root(old, 'mosaic20/d/profile_a.py'):
        raise ValueError('unexpected runtime origin')
    if Path(profile_a.v2.__file__).resolve() != on_root(old, 'mosaic20/d/final_a_v2.py'):
        raise ValueError('expected audited final_a_v2')
    tok = Tokenizer.from_file(str(tokpath))
    tok.no_padding()
    tok.no_truncation()
    if [tok.encode(c, add_special_tokens=False).ids for c in 'ABCD'] != [[32], [33], [34], [35]]:
        raise ValueError('tokenizer B1 alphabet')
    tasks, eos = admitted_tasks(args, workspace, tok) if args.mode == 'generate' else ([], frozenset())

    out = local_payload(args.output, workspace)
    if not out.parent.is_dir():
        raise ValueError('output parent must already exist')
    out.mkdir(exist_ok=args.mode == 'generate')
    if out.resolve().parent != out.parent:
        raise ValueError('invalid output directory')
    identity = {'arm': args.arm, 'recipe': args.recipe_sha, 'binding': args.binding_sha, 'manifest': args.manifest_sha}
    meta = out / 'identity.json'
    if meta.exists():
        if json.loads(meta.read_bytes()) != identity:
            raise ValueError('output directory belongs to another run')
    else:
        atomic_row(meta, identity)

    torch.manual_seed(19)
    journal = out / f'events-{time.time_ns()}.jsonl'
    with journal.open('x', encoding='utf-8', newline='\n') as stream:
        def emit(event, **payload):
            row = dict(event=event, wall_utc=time.time(), **payload)
            print(json.dumps(row, default=str, allow_nan=False), file=stream, flush=True)
            print(event, flush=True)

        def read_path(value):
            if value not in ('summaries/d_local.jsonl', 'summaries/d_rank.json', 'data/train.jsonl') and value not in bank_paths:
                raise ValueError(f'unexpected read by frozen bench: {value}')
            return on_root(old, value)

        bank_paths = {bank['path'] for bank in recipe.get('layers', [])}
        emit('start', identity=identity, python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(), tokenizer_sha256=binding['tokenizer_sha256'], seed=19)
        with torch.inference_mode(), patch.object(bench, 'Path', read_path), patch.object(
            profile_a.v2, 'ROOT', model_root
        ), patch.object(profile_a.v2, 'DP', on_root(old, 'mosaic20/d/dp6_protected.json')):
            model, head = profile_a.assemble(recipe, emit, 'dd5', recipe_sha=args.recipe_sha)
        with torch.inference_mode():
            if args.mode == 'smoke':
                historical_smoke(bench, model, head, tok, torch, old, binding, spec, recipe, inputs, emit)
            else:
                original = bench.hf.eager_attention_forward

                def attention(mod, query, *pos, **kwargs):
                    fn = original if query.shape[2] == 1 else bench.head_sliced
                    return fn(mod, query, *pos, **kwargs)

                with patch.object(bench.hf, 'eager_attention_forward', attention):
                    if args.mode == 'speed':
                        speed(bench, model, head, tok, torch, model_root, args.prefixes, args.decode_steps, emit)
                    else:
                        for index, (task, tokens) in enumerate(tasks):
                            target = out / f'task-{index:05}.json'
                            if target.is_file():
                                previous = json.loads(target.read_bytes())
                                if previous['id'] != task['id'] or previous['token_sha256'] != task['token_sha256']:
                                    raise ValueError('checkpoint token binding')
                                continue
                            result = generate(bench, model, head, tok, torch, task, tokens, eos)
                            atomic_row(target, {'id': task['id'], 'arm': args.arm,
                                               'token_sha256': task['token_sha256'], **result})
                            emit('task_committed', id=task['id'], elapsed_s=result['elapsed_s'])
        emit('done', **bench.telemetry())


def parse():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('smoke', 'speed', 'generate'))
    cli.add_argument('--workspace', type=Path, default=Path('E:/MosaicXXI'))
    cli.add_argument('--xx', type=Path, default=Path('E:/MosaicXX'))
    cli.add_argument('--xix', type=Path, default=Path('E:/MosaicXIX'))
    cli.add_argument('--inputs', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--arm', choices=('dp6', *(f'{kind}{seed}' for kind in ('shared','private','owner','frozen')
                                               for seed in (2001,2002,2003))), required=True)
    cli.add_argument('--binding-sha', required=True)
    cli.add_argument('--signatures-sha', required=True)
    cli.add_argument('--decode-steps', type=int, choices=(8, 256), default=8)
    cli.add_argument('--prefixes', type=int, choices=(1, 3), default=1)
    cli.add_argument('--recipe', type=Path)
    cli.add_argument('--recipe-sha')
    cli.add_argument('--manifest', type=Path)
    cli.add_argument('--manifest-sha')
    cli.add_argument('--protocol-sha')
    args = cli.parse_args()
    if args.mode == 'generate' and not all((args.recipe, args.recipe_sha, args.manifest, args.manifest_sha, args.protocol_sha)):
        cli.error('generation requires frozen recipe and admitted manifest')
    if args.mode != 'generate' and args.arm not in ('dp6', 'shared2001'):
        cli.error('open modes are defined only for the primary pair')
    return args


if __name__ == '__main__':
    main(parse())
