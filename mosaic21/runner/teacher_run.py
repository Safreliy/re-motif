"""Generate exact-weight reference completions with audited layer streaming."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run


class TaskTimeout(Exception):
    pass


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)


def memory(torch):
    result = dict(cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                  cuda_peak_reserved=torch.cuda.max_memory_reserved(),
                  placement='one CUDA layer at a time; model shards and exact PLE mmap on CPU')
    if os.name == 'nt':
        import ctypes

        class ProcessMemory(ctypes.Structure):
            _fields_ = [('size', ctypes.c_uint32), ('page_faults', ctypes.c_uint32),
                        ('sizes', ctypes.c_size_t*8)]

        info = ProcessMemory()
        info.size = ctypes.sizeof(info)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(info), info.size)
        if ok:
            result.update(cpu_peak_working_set_bytes=info.sizes[0], cpu_working_set_bytes=info.sizes[1])
    return result


def generate_task(task, prompt, eos, timeout, progress, step, *, pilot_steps=0, clock=time.monotonic):
    identity = {'id': task['id'], 'token_sha256': task['token_sha256']}
    state = json.loads(progress.read_bytes()) if progress.is_file() else {
        **identity, 'output_ids': [], 'elapsed_s': 0.0, 'stop': None,
    }
    if any(state[key] != value for key, value in identity.items()):
        raise ValueError('teacher generation checkpoint binding')
    tokens = state['output_ids']
    seconds = state['elapsed_s']
    while state['stop'] is None:
        started = clock()
        remaining = timeout - seconds
        token = None
        try:
            if remaining <= 0:
                raise TaskTimeout
            token = step(task, prompt + tokens, started + remaining)
        except TaskTimeout:
            state['stop'] = 'timeout'
        seconds += clock() - started
        if token is not None:
            tokens.append(token)
        if seconds >= timeout:
            state['stop'] = 'timeout'
        elif state['stop'] is None and tokens and tokens[-1] in eos:
            state['stop'] = 'eos'
        elif state['stop'] is None and len(tokens) == task['max_new_tokens']:
            state['stop'] = 'token_limit'
        elif state['stop'] is None and pilot_steps and len(tokens) == pilot_steps:
            state['stop'] = 'pilot_cap'
        state['elapsed_s'] = seconds
        run.atomic_row(progress, state)
    return dict(output_ids=tokens, elapsed_s=seconds, stop=state['stop'],
                status='timeout' if state['stop']=='timeout' else 'ok')


def verify_diagnostic(path, task, arm, target_count):
    row = json.loads(path.read_bytes())
    if (row['id'], row['arm'], row['token_sha256'], row['status']) != (
        task['id'], arm, task['token_sha256'], 'ok'
    ):
        raise ValueError(f'teacher diagnostic checkpoint binding: {path}')
    if task['kind'] == 'B1':
        logits = row['logits']
        if (len(logits) != 4 or not all(math.isfinite(x) for x in logits)
            or row['pred'] != max(range(4), key=logits.__getitem__)):
            raise ValueError(f'teacher B1 checkpoint logits: {path}')
    elif task['kind'] == 'NLL':
        if row['targets'] != target_count or not math.isfinite(row['nll_sum']) or row['nll_sum'] < 0:
            raise ValueError(f'teacher NLL checkpoint targets: {path}')
    else:
        raise ValueError('unknown teacher diagnostic kind')


def main(args):
    verification_started = time.monotonic()
    workspace = args.workspace.resolve()
    if not Path.cwd().resolve().is_relative_to(workspace):
        raise ValueError('teacher CWD must be under XXI')
    if not sys.dont_write_bytecode or not sys.flags.isolated or any(
        os.environ.get(key) != '1' for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
    ):
        raise ValueError('start with -IB and offline flags')
    for key in ('TMP', 'TEMP', 'HF_HOME', 'TORCH_HOME', 'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH'):
        if key not in os.environ or not Path(os.environ[key]).resolve().is_relative_to(workspace):
            raise ValueError(f'{key} must be inside XXI')
    manifest = json.loads(run.read_checked(run.local_payload(args.manifest, workspace), args.manifest_sha))
    if manifest['protocol_sha256'] != args.protocol_sha or args.arm not in manifest['arms']:
        raise ValueError('teacher is outside the admitted protocol or comparison')
    if args.pilot_rounds and (manifest['split'] != 'open' or args.mode != 'generate'):
        raise ValueError('teacher round cap is permitted only for an open generation pilot')
    if (args.mode == 'diagnostics') != (manifest.get('purpose') == 'diagnostics'):
        raise ValueError('teacher mode and manifest purpose differ')
    teacher_timeout = manifest.get('task_timeout_seconds')
    if args.mode == 'generate' and teacher_timeout != 180:
        raise ValueError('teacher and dd5 generation must share the frozen task timeout of 180 seconds')
    binding = json.loads(run.read_checked(run.local_payload(args.binding, workspace), args.binding_sha))
    if binding['revision'] != '96ea0a8503cae69ab63ba4710bce595e50d2998e':
        raise ValueError('teacher revision')
    if manifest['arm_recipe_sha256'][args.arm] != args.binding_sha:
        raise ValueError('task manifest does not bind teacher')
    if binding['script_sha256'] != run.sha(Path(__file__)):
        raise ValueError('teacher script SHA')
    roots = {'xix': args.xix.resolve(), 'xx': args.xx.resolve()}
    for tag, files in binding['files'].items():
        for path, digest in files.items():
            if run.sha(run.on_root(roots[tag], path)) != digest:
                raise ValueError(f'teacher fixed file SHA: {tag}/{path}')
    model_root = run.on_root(roots['xix'], 'model')
    tokpath = model_root / 'tokenizer.json'
    if run.sha(tokpath) != manifest['tokenizer_sha256']:
        raise ValueError('teacher tokenizer binding')
    sys.path[1:1] = [str(roots['xx']), str(roots['xix'])]
    import torch
    from tokenizers import Tokenizer
    from mosaic19.model19.teacher import Teacher, hf
    from mosaic19.inference.scoring import score
    from mosaic20.teacher.branches import run_layers
    from mosaic20.teacher.evaluate import batches
    import importlib.metadata
    if (torch.__version__ != binding['torch'] or importlib.metadata.version('transformers') != binding['transformers']
        or run.sha(Path(hf.__file__)) != binding['modeling_sha256']):
        raise ValueError('teacher environment binding')
    tok = Tokenizer.from_file(str(tokpath))
    tok.no_padding()
    tok.no_truncation()
    if [tok.encode(c,add_special_tokens=False).ids for c in 'ABCD'] != [[32],[33],[34],[35]]:
        raise ValueError('teacher B1 vocabulary binding')
    prompts = run.jsonl(run.read_checked(run.on_root(workspace, manifest['prompt_file']), manifest['prompt_sha256']))
    if [row['id'] for row in prompts] != manifest['task_ids'] or len(prompts) != len(set(manifest['task_ids'])):
        raise ValueError('teacher prompt coverage')
    incoming = []
    for row in prompts:
        ids = tok.encode(row['prompt'], add_special_tokens=False).ids
        if args.mode == 'diagnostics' and row.get('kind') == 'NLL':
            ids = ids[:256]
        if not 2 <= len(ids) <= 2048 or run.token_sha(ids) != row['token_sha256']:
            raise ValueError('teacher prompt SHA or length')
        if args.mode == 'generate' and row['max_new_tokens'] != {'sql':128,'python':64,'documents':64}[row['domain']]:
            raise ValueError('teacher generation token budget')
        incoming.append((row, ids))
    eos = set(manifest['eos_ids'])
    if eos != {248044,248046}:
        raise ValueError('teacher EOS binding')
    out = run.local_payload(args.output, workspace)
    out.mkdir(exist_ok=True)
    identity = {'arm': args.arm, 'manifest': args.manifest_sha, 'binding': args.binding_sha,
                'mode': args.mode, 'batch': args.batch, 'pilot_rounds': args.pilot_rounds}
    meta = out / 'identity.json'
    if meta.exists():
        if json.loads(meta.read_bytes()) != identity:
            raise ValueError('teacher checkpoint identity')
    else:
        run.atomic_row(meta, identity)

    torch.manual_seed(19)
    started = time.monotonic()
    emit('preflight', elapsed_s=started-verification_started)
    teacher = Teacher(str(model_root))
    torch.cuda.synchronize()
    initialized = time.monotonic()
    emit('teacher_init', elapsed_s=initialized-started, **memory(torch))
    with torch.inference_mode():
        mixer, head = teacher.mixer(), teacher.head()
        torch.cuda.synchronize()
        emit('mixer_and_head_load', elapsed_s=time.monotonic()-initialized, **memory(torch))

        def next_token(task, sequence, deadline):
            torch.cuda.reset_peak_memory_stats()
            docs = [torch.tensor([sequence])]
            completed = 0

            def check(layer):
                nonlocal completed
                completed = layer + 1
                if time.monotonic() >= deadline:
                    raise TaskTimeout

            try:
                states = run_layers(teacher, docs, {}, None, check)['teacher']
                state = states[0].to(teacher.device)
                return int(head(mixer(state)[:, -1]).argmax(-1).item())
            finally:
                # The teacher streams the routed FP8 payload and scales to CUDA.
                # This is the nominal tensor payload, not a bus throughput measurement.
                routed = completed * 805_502_976
                embedding = teacher.embedding
                element_bytes = embedding.element_size() if embedding is not None else 2
                state_bytes = len(sequence) * teacher.config.hidden_size * teacher.config.hc_count * element_bytes
                emit('forward', id=task['id'], sequence_tokens=len(sequence), completed_layers=completed,
                     nominal_routed_h2d_bytes=routed, nominal_activation_h2d_bytes=completed*state_bytes,
                     nominal_activation_d2h_bytes=completed*state_bytes,
                     transfer_excludes='dense and PLE tensors, initial embedding, final head and allocator overhead',
                     **memory(torch))

        if args.mode == 'generate':
            for index, (task, prompt) in enumerate(incoming):
                target = out / f'task-{index:05}.json'
                progress = out / f'task-{index:05}.progress.json'
                result = generate_task(task, prompt, eos, teacher_timeout, progress, next_token,
                                       pilot_steps=args.pilot_rounds)
                if result['stop'] == 'pilot_cap':
                    emit('pilot_task', id=task['id'], **result)
                    continue
                tokens = result['output_ids']
                payload = dict(id=task['id'], arm=args.arm, token_sha256=task['token_sha256'],
                               text=tok.decode(tokens[:-1] if tokens and tokens[-1] in eos else tokens,
                                               skip_special_tokens=False), **result)
                if target.exists():
                    if json.loads(target.read_bytes()) != payload:
                        raise ValueError('teacher completed row differs from checkpoint')
                else:
                    run.atomic_row(target, payload)
                emit('task_committed', id=task['id'], stop=result['stop'], elapsed_s=result['elapsed_s'])
        else:
            pending = []
            for i, (task, ids) in enumerate(incoming):
                target = out / f'task-{i:05}.json'
                if target.exists():
                    verify_diagnostic(target, task, args.arm, len(ids)-1)
                else:
                    pending.append((target, task, ids))
            chunks, positions = batches([torch.tensor([ids]) for _, _, ids in pending], args.batch)
            states = run_layers(teacher, chunks, {}, None, lambda layer: None)['teacher'] if pending else []
            for (target,task,ids),(chunk,offset) in zip(pending, positions, strict=True):
                hidden = mixer(states[chunk][offset:offset+1].to(teacher.device))
                if task['kind'] == 'B1':
                    logits = head(hidden[:, -1])[0, [32,33,34,35]].float().tolist()
                    result = dict(logits=logits, pred=max(range(4), key=logits.__getitem__))
                elif task['kind'] == 'NLL':
                    metrics = score(head,hidden[0,:-1],torch.tensor([ids],device=teacher.device))
                    result = dict(nll_sum=metrics['nll'], targets=metrics['targets'])
                else:
                    raise ValueError('unknown teacher diagnostic kind')
                run.atomic_row(target, dict(id=task['id'], arm=args.arm,
                               token_sha256=task['token_sha256'], status='ok', **result))
    emit('done', elapsed_s=time.monotonic()-started, **memory(torch))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('generate','diagnostics'))
    cli.add_argument('--workspace', type=Path, default=Path('E:/MosaicXXI'))
    cli.add_argument('--xix', type=Path, default=Path('E:/MosaicXIX'))
    cli.add_argument('--xx', type=Path, default=Path('E:/MosaicXX'))
    cli.add_argument('--manifest', type=Path, required=True)
    cli.add_argument('--manifest-sha', required=True)
    cli.add_argument('--protocol-sha', required=True)
    cli.add_argument('--binding', type=Path, required=True)
    cli.add_argument('--binding-sha', required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--pilot-rounds', type=int, choices=(0, 3), default=0)
    cli.add_argument('--batch', type=int, choices=(1,), default=1)
    cli.set_defaults(arm='teacher')
    main(cli.parse_args())
