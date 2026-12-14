"""Read ordered raw GPU logs or export individual series to temporary JSONL."""
import argparse
import json
from pathlib import Path


def records(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.glob('*.json') if p.stem.isdecimal())
        if not files:
            raise ValueError(f'No numbered records in {path}')
        for i, file in enumerate(files):
            if int(file.stem) != i:
                raise ValueError(f'Expected item {i}, got {file}')
            yield json.loads(file.read_bytes())
    else:
        with path.open(encoding='utf8') as stream:
            for line in stream:
                yield json.loads(line)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('series', nargs='+')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.series:
        if not name.isalnum():
            parser.error('Use a series ID, e.g. z90')
        lines = [json.dumps(r, separators=(',', ':')) + '\n' for r in records(args.raw/name)]
        destination = args.out/(name+'.jsonl')
        with destination.open('x', encoding='utf8') as stream:
            stream.writelines(lines)
        print(destination, len(lines))
