"""Freeze a local archive for transfer, excluding all data and in-flight files."""
from pathlib import Path
import sys
import zipfile

if __name__=='__main__':
    for name in sys.argv[1:]:
        assert Path(name+'.done').exists(), name
        with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as out:
            for path in sorted(Path().glob(name+'.*'))+sorted(Path(name).glob('*')):
                if path.suffix in ('.json','.jsonl','.pt','.done','.log','.plan','.first_failure'):
                    out.write(path)
