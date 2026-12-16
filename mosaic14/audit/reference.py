"""Optional cross-version audit. Run only with trusted source archives and modules."""
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import torch


def load_model(path, package):
    spec = importlib.util.spec_from_file_location(
        package, path / 'model.py', submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[package] = module
    sys.modules[package + '.model'] = module
    spec.loader.exec_module(module)
    return module


def run(module, kind):
    torch.manual_seed(17)
    model = module.Model(module.Config(kind=kind, stage_skip=True, stage_scale='dense', seed=17))
    seq = torch.arange(257)[None, :] * 73 % 4096
    logits = model(seq[:, :-1])
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), seq[:, 1:].flatten())
    loss.backward()
    tensors = dict(model.state_dict(), logits=logits.detach(), loss=loss.detach())
    for name, p in model.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError(name)
        tensors['grad.' + name] = p.grad.detach()
    return tensors, model.budget(), model.ffn.routes.tolist()


def check(old, new):
    summary = {}
    for kind in ('hier', 'flat'):
        expected, budget, routes = run(old, kind)
        actual, current, graph = run(new, kind)
        if budget != current or routes != graph or expected.keys() != actual.keys():
            raise ValueError(kind)
        for key, val in expected.items():
            torch.testing.assert_close(actual[key], val, rtol=0, atol=0, msg=key)
        summary[kind] = dict(budget=current, routes=graph, checks=len(actual),
                             loss=actual['loss'].item(), chains=len(set(map(tuple, graph))))
    a, b = [summary[k]['routes'] for k in ('hier', 'flat')]
    if list(map(Counter, zip(*a))) != list(map(Counter, zip(*b))):
        raise ValueError('port frequencies')
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('candidate', type=Path, nargs='?', default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as directory, zipfile.ZipFile(args.archive) as z:
        base = Path(directory)
        hashes = {}
        for name in ('model.py', 'hierarchy.py'):
            (base / name).write_bytes(z.read('mosaic13/' + name))
            for label, path in [('XIII', base), ('XIV', args.candidate)]:
                hashes[label + '/' + name] = hashlib.sha256((path / name).read_bytes()).hexdigest()
        results = check(load_model(base, 'original'), load_model(args.candidate, 'candidate'))
        print(json.dumps(dict(torch=torch.__version__, hashes=hashes, results=results), indent=2))


if __name__ == '__main__':
    main()
