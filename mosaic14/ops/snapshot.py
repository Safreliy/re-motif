from pathlib import Path
import zipfile
with zipfile.ZipFile('snap.zip','w',8) as z:
    for p in Path('raw').rglob('*'):
        if p.is_file() and p.suffix in {'.json','.jsonl','.rc','.log','.csv'}:
            z.writestr(p.as_posix(),p.read_bytes())
