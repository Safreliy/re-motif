"""Send previously verified bytes by SCP, only while worker runs return18.py."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from archive import remote


def main(stage):
    src = Path("scratch/archive/b180712.pt")
    expected = json.loads(Path('mosaic18/runs/b180712/result.json').read_bytes())['sha256']
    if not src.is_file() or src.is_symlink() or src.stat().st_size > 384 << 20:
        raise ValueError(src)
    with src.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise ValueError('archive SHA mismatch')
        f.seek(0)
        for i, _ in enumerate(range(0, src.stat().st_size, 48 << 20)):
            block = f.read(48 << 20)
            local = src.parent / f'return18-{stage}-{i}.part'
            if sum(p.stat().st_size for p in src.parent.iterdir()) + len(block) > 2**31:
                raise ValueError('archive allocation')
            dest = 'C:/MosaicXVIII/' + local.name
            check = f"""
            $w=Get-Content C:/MosaicXVIII/worker.log -Tail 1 | ConvertFrom-Json
            if ($w.active -ne 'eval_{stage}' -or $w.owner -ne 14584) {{ throw 'worker state' }}
            if ((Test-Path '{dest}') -or (Test-Path '{dest}.tmp')) {{throw 'already exists'}}
            if ([IO.DriveInfo]::new('C').AvailableFreeSpace -lt {int(10.24*2**30)+len(block)}) {{throw 'reserve'}}
            """
            if i:
                previous = 'C:/MosaicXVIII/return18-' + stage + '-' + str(i-1) + '.part'
                check += f"if (Test-Path '{previous}') {{throw 'previous block pending'}}"
            remote(check)
            with local.open('xb') as out:
                out.write(block)
            subprocess.run(['scp', str(local), 'gpu-5070-ti:'+dest+'.tmp'], check=True)
            remote(f"""if ((Get-FileHash '{dest}.tmp').Hash -ne '{hashlib.sha256(block).hexdigest()}') {{throw 'chunk SHA'}}
            Move-Item -LiteralPath '{dest}.tmp' -Destination '{dest}'""")
            local.unlink()
            print(stage, i, len(block), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['smoke','dev','sealed'])
    os.umask(0o077)
    main(parser.parse_args().stage)
