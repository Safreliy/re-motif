"""Audit both seal versions and a frozen campaign without access to checkpoints."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

if __package__:
    from .cohort import BASES, ELIGIBLE, MAIN, best, identity, tuned_index
    from .state import restored
    from .paired import evaluation, read_run, require
else:
    from cohort import BASES, ELIGIBLE, MAIN, best, identity, tuned_index
    from state import restored
    from paired import evaluation, read_run, require

SOURCE = 'f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1'
REJECTED = 'b631eed7230ab1f55c9df761a345fcf9dac4f15ee804d1a0820a991c2284f27b'
SEALED = '2df8076453700aeee38d3577cbf6a4d440e2a17c89b947a4295bb9a741d51544'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def pinned(path, digest):
    raw = path.read_bytes()
    require(sha(raw) == digest, f'wrong hash of {path.name}')
    return json.loads(raw)


def verify_replacement(rejected, final):
    require(final['excluded_set_sha256'][:-1]==rejected['excluded_set_sha256'],
            'changed exclusions')
    fields = ('rank','index','n_tokens','normalized','body','bpe','sha256')
    def retained(manifest, removed):
        return [tuple(d[k] for k in fields) for d in manifest['docs'] if d['rank']!=removed]
    old = retained(rejected,7812)
    require(len(old)==127 and old==retained(final,7937), 'changed retained documents')
    require(final['docs'][-1]['rank']==7937 and final['docs'][-1]['n_tokens']==5341 and
            final['n_tokens']-rejected['n_tokens']==5341-538, 'replacement size')


def audit_seal(root):
    meta = pinned(root/'data.json', SOURCE)
    rejected = pinned(root/'manifest.json', REJECTED)
    final = pinned(root/'manifest2.json', SEALED)
    require(final['version'] == 2, 'title check missing')
    for manifest, filename, expected, digest in [
            (rejected, 'holdout_audit.json', 1, REJECTED),
            (final, 'check2.json', 0, SEALED)]:
        check = json.loads((root/filename).read_bytes())
        require(check['manifest_sha256'] == digest, 'wrong audit')
        require(manifest['data_sha256'] == SOURCE, 'wrong source')
        require(manifest['excluded'] == meta['splits'], 'exclusion sizes')
        require(check['overlap']['bpe_fit'] == 0, 'BPE fit')
        for key in ('normalized', 'body', 'sha256', 'bpe', 'title'):
            require(check['overlap'][key] == dict(within=0, old=expected if key=='title' else 0),
                    key)
        for path, value in manifest['verified'].items():
            require(meta['files'][path] == value, path)
        order = list(range(manifest['source_docs']))
        random.Random(meta['seed']).shuffle(order)
        docs = manifest['docs']
        require(len(docs) == check['docs'] == 128, 'count')
        lengths = [d['n_tokens'] for d in docs]
        require(check['lengths'] == dict(min=min(lengths), max=max(lengths), sum=sum(lengths)),
                'lengths')
        require(manifest['n_tokens'] == sum(lengths), 'total')
        for i, d in enumerate(docs):
            require(d['id'] == i and order[d['rank']] == d['index'] and
                    d['rank'] >= meta['splits']['train']['docs'], 'order')
    ids = lambda m: {d['sha256'] for d in m['docs']}
    require(len(ids(rejected) & ids(final)) == 127, 'replacement count')
    verify_replacement(rejected, final)
    return final


def roster(winner):
    require(winner in ELIGIBLE, 'incomplete A/B/C selection')
    main = BASES + ELIGIBLE + ('evo_loss','evo_gradient','evo_random','evo_unchanged')
    wall = BASES + (winner,)
    large = tuple('large_'+name for name in wall if name!='tied')
    return {f'{prefix}{name}_{seed}':(name,seed,seconds)
            for prefix,names,seeds,seconds in [('',main,MAIN,0),('wall_',wall,MAIN,48),
                                              ('',large,MAIN[:2],0)]
            for name in names for seed in seeds}


def registered_tuning(name):
    label, sep, rate = name.rpartition('_197_')
    candidates = BASES + ELIGIBLE + ('evo_loss','evo_gradient','evo_random','evo_unchanged')
    large = tuple('large_'+k for k in BASES+ELIGIBLE if k!='tied')
    return bool(sep and rate in ('0.0015','0.003') and label in candidates+large)


def plan_hashes(entries):
    """Match the LF ids list and sorted config map recorded before freeze."""
    ids = [r['name'] for r in entries]
    configs = {r['name']:r['config'] for r in entries}
    return dict(ids=sha((json.dumps(ids,indent=2)+'\n').encode()),
                configs=sha(json.dumps(configs,sort_keys=True,separators=(',',':'),allow_nan=False).encode()))


def check_checkpoint_history(entries, archive):
    current = {e['name']:e['checkpoint_sha256'] for e in entries}
    for name,digest in archive.items():
        require(current.get(name)==digest,'historical checkpoint mismatch '+name)


def preflight(raw, freeze, expected_sha, history=None):
    plan = pinned(freeze, expected_sha)
    require(plan['manifest_sha256'] == SEALED and plan['data_sha256'] == SOURCE, 'campaign split')
    names = [entry['name'] for entry in plan['runs']]
    require(names and len(set(n.casefold() for n in names)) == len(names), 'duplicate runs')
    fingerprints = [entry['checkpoint_sha256'] for entry in plan['runs']]
    require(len(set(fingerprints)) == len(names), 'duplicate checkpoint hash')
    tuning = {path.parent.name:read_run(path)
              for path in raw.glob('*_197_*/metrics.jsonl')
              if registered_tuning(path.parent.name)}
    require(all(r['data']==SOURCE and sum(d['n_tokens'] for d in r['docs'])==321863
                for r in tuning.values()), 'tuning data')
    _, selected = tuned_index(tuning)
    expected = roster(best(selected))
    require(set(names)==expected.keys(), f'roster mismatch {sorted(set(names)^expected.keys())}')
    result = {}
    grid = {f'{label}_197_{lr}' for label,_,_ in expected.values() for lr in (.0015,.003)}
    require(tuning.keys()==grid, 'unexpected or missing tuning runs')
    dev_shape = tuple(d['n_tokens'] for d in next(iter(tuning.values()))['docs'])
    require(len(dev_shape)==60 and all(tuple(d['n_tokens'] for d in run['docs'])==dev_shape
                                      for run in tuning.values()), 'tuning dev articles')
    for entry in plan['runs']:
        name = entry['name']
        require(re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_.-]*', name) and not name.endswith('.'), 'name')
        cfg = entry['config']
        cfg_sha = sha(json.dumps(cfg, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())
        require(cfg_sha == entry['config_sha256'], 'config hash')
        require(re.fullmatch('[0-9a-f]{64}', entry['checkpoint_sha256']), 'checkpoint hash')
        run = read_run(raw/name/'metrics.jsonl')
        require(run['data'] == SOURCE and run['config'] == cfg and run['seed'] == entry['seed']
                and run['tokens'] == entry['tokens'] and run['seconds'] == entry['train_s']
                and run['curve'][-1]['step'] == entry['step'], 'does not match training')
        label, seed, wall = expected[name]
        require(cfg['batch'] * run['seq'] == 8192 and cfg['steps'] == 4096 and
                entry['tokens'] == entry['step'] * 8192 and (wall or entry['step'] == 4096),
                'frozen budget '+name)
        lengths = tuple(d['n_tokens'] for d in run['docs'])
        require(dev_shape == lengths,
                'frozen dev articles '+name)
        require(label in selected and identity(cfg)==identity(selected[label]['config'])
                and run['seed']==seed and run['wall']==wall and cfg.get('save')
                and run['budget']['params']==selected[label]['budget']['params']
                and sum(d['n_tokens'] for d in run['docs'])==321863, 'selection mismatch '+name)
        model = cfg['model']
        if label.startswith('large_'):
            shape = model.get('d'),run['seq'],model.get('heads'),model.get('hidden')
            require(shape==(384,512,6,384 if label=='large_narrow' else 1152), 'scale '+name)
        else:
            require(model.get('d',256)==256 and run['seq']==256, 'main shape '+name)
        snapshot = raw/name/'restored.json'
        if snapshot.exists():
            saved = json.loads(snapshot.read_bytes())
            require(saved['name']==name and saved['checkpoint_sha256']==entry['checkpoint_sha256'],
                    'restored checkpoint differs from freeze '+name)
            restored(saved,run)
            require(saved['exact'], 'restored dev differs '+name)
        result[name] = run
    if history is not None:
        archived = json.loads(history.read_bytes())
        for key,run in {**tuning,**result}.items():
            require(archived.get(key)==run['sha256'],'training journal hash '+key)
        design = history.with_name('plan_hashes.json')
        if design.exists():
            require(plan_hashes(plan['runs'])==json.loads(design.read_bytes()),'pre-freeze plan mismatch')
        checkpoints = history.with_name('checkpoint_hashes.json')
        if checkpoints.exists():
            check_checkpoint_history(plan['runs'],json.loads(checkpoints.read_bytes()))
    return plan, result


def verified_counts(runs):
    counts = {'d256_tokens':0, 'd256_wall':0, 'd384_tokens':0}
    labels = set()
    for name, run in runs.items():
        labels.add(name.removeprefix('wall_').rsplit('_',1)[0])
        group = 'd384_tokens' if run['seq']==512 else 'd256_wall' if run['wall'] else 'd256_tokens'
        counts[group] += 1
    require(tuple(counts.values())==(84,42,12) and len(labels)==20, 'campaign budget counts')
    return counts, len(runs)+2*len(labels)


def campaign(raw, manifest, freeze, expected_sha, history=None):
    plan, training = preflight(raw,freeze,expected_sha,history)
    names = list(training)
    paths = list(raw.rglob('sealed.jsonl'))
    require(set(paths) == {raw/n/'sealed.jsonl' for n in names}, 'missing or unexpected scores')
    result = {}
    for entry in plan['runs']:
        name = entry['name']
        run = training[name]
        blob = (raw/name/'sealed.jsonl').read_bytes()
        row = json.loads(blob)
        require(row['event'] == 'sealed' and row['manifest_sha256'] == SEALED
                and row['freeze_sha256'] == expected_sha, 'unregistered result')
        require(all(row[k] == v for k, v in entry.items()), 'frozen fields changed')
        require([(d['id'],d['n_tokens']) for d in row['docs']] ==
                [(d['id'],d['n_tokens']) for d in manifest['docs']], 'sealed documents')
        result[name] = dict(run, nll=evaluation(row), docs=row['docs'], ppl=row['ppl'],
                            checkpoint_sha256=entry["checkpoint_sha256"], sealed_sha256=sha(blob), data=SEALED, curve=[], target_s=None)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', type=Path, required=True)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--sha')
    parser.add_argument('--history',type=Path,help='verify all 178 training and tuning journals')
    parser.add_argument('--preflight',action='store_true',help='audit frozen training set without reading scores')
    args = parser.parse_args()
    manifest = audit_seal(args.seal)
    print(SEALED, len(manifest['docs']), manifest['n_tokens'])
    if args.preflight or any((args.freeze, args.raw, args.sha, args.history)):
        if not all((args.freeze, args.raw, args.sha)):
            parser.error('provide --raw, --freeze and --sha together')
        if args.preflight:
            plan, runs = preflight(args.raw,args.freeze,args.sha,args.history)
            print('plan hashes',plan_hashes(plan['runs']))
            counts,journals = verified_counts(runs)
            print('freeze SHA256',args.sha)
            print('verified roster',len(runs),counts)
            if args.history:
                print('matched training and tuning journal hashes',journals)
            print('distinct checkpoint hashes',len(runs))
            print('independent restoration records',sum((args.raw/n/'restored.json').exists() for n in runs))
            if args.history:
                path = args.history.with_name('checkpoint_hashes.json')
                print('historical checkpoint hashes',len(json.loads(path.read_bytes())) if path.exists() else 0)
            raise SystemExit(0)
        for name, run in campaign(args.raw, manifest, args.freeze, args.sha, args.history).items():
            print(name, run['ppl'], run['sealed_sha256'])
