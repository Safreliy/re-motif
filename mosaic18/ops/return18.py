"""Worker-side transport only. Receive one archived model in small verified segments."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import time


def main():
    stage = sys.argv[1]
    if stage not in ('smoke', 'dev', 'sealed') or sys.argv[-2:] != ['--stdin', 'b180712']:
        raise ValueError('invalid stage')
    target = json.loads(Path('runs/b180712/result.json').read_bytes())
    size = target['checkpoint_space']['file_bytes']
    if not 0 < size < 384 << 20:
        raise ValueError(size)
    frame = bytearray(struct.pack('<Q', size))
    end = time.monotonic() + 360
    for i, start in enumerate(range(0, size, 48 << 20)):
        path = Path(f'return18-{stage}-{i}.part')
        while not path.exists():
            if time.monotonic() > end:
                raise TimeoutError(path)
            time.sleep(.25)
        if path.is_symlink() or path.resolve().parent != Path.cwd():
            raise ValueError(path)
        block = path.read_bytes()
        if len(block) != min(size - start, 48 << 20):
            raise ValueError(path)
        frame.extend(block)
        path.unlink()  # consumed transfer segment only
        print('received', i, len(block), flush=True)
    sha = hashlib.sha256(memoryview(frame)[8:]).hexdigest()
    if sha != target['sha256']:
        raise ValueError('return SHA mismatch')
    print('verified', size, sha, flush=True)
    subprocess.run([sys.executable, '-B', '-u', '-m', 'mosaic18.eval.final', *sys.argv[1:]],
                   input=bytes(frame), check=True)


if __name__ == '__main__':
    main()
