"""Extract verified CE adapters for the CLI or full evaluation, without loading torch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tarfile


def restore(root, results, sequence, cli=None):
    expected = {name: rec['sha256'] for name, rec in sequence['paths'].items()}
    if cli is not None:
        selected = {domain[role]['path']: domain[role]['sha256']
                    for domain in cli['domains'].values()
                    for role in ('address', 'practical')}
        if len(selected) != 4 or not selected.items() <= expected.items():
            raise ValueError('CLI and sequence disagree')
        expected = selected
    with (results/'training_dev.csv').open(encoding='utf8', newline='') as f:
        catalog = {row['map_path']: row['map_archive'] for row in csv.DictReader(f)}
    groups = {}
    for name in expected:
        source = 'language_controls.tar.gz' if name.startswith('ce/qpack/') else catalog[name]
        if Path(source).name != source or not source.endswith('.tar.gz'):
            raise ValueError('invalid archive path')
        groups.setdefault(source, set()).add(name)
    root = root.resolve()
    found = set()
    for source, names in groups.items():
        with tarfile.open(results/source, mode='r|gz') as archive:
            for m in archive:
                if m.name not in names:
                    continue
                target = root/m.name
                if (m.name in found or not m.isfile() or m.size > 2100000
                        or not m.name.startswith('ce/') or target.suffix != '.pt'
                        or not target.resolve().is_relative_to(root) or target.is_symlink()):
                    raise ValueError('unexpected member '+m.name)
                data = archive.extractfile(m).read()
                if hashlib.sha256(data).hexdigest() != expected[m.name]:
                    raise ValueError('invalid SHA256 for '+m.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if target.read_bytes() != data:
                        raise FileExistsError(str(target))
                else:
                    with target.open('xb') as out:
                        out.write(data)
                found.add(m.name)
    if set(expected) != found:
        raise FileNotFoundError(sorted(set(expected)-found))
    return len(found)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('.'))
    parser.add_argument('--all', action='store_true', help='all 96 C/E adapters')
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    plan = json.loads((base/'train/plans/ce_sequence.json').read_text(encoding='utf8'))
    cli = None if args.all else json.loads((base/'search/results/cli-selection.json').read_text(encoding='utf8'))
    print(restore(args.out, base/'results', plan, cli), 'verified adapters')
