"""Use an E-only venv with a single PyPI wheel for local parquet reading."""
from pathlib import Path
import subprocess,sys,importlib.util,json,hashlib
py=sys.executable
if not any(importlib.util.find_spec(k) for k in ('polars','pyarrow','duckdb')):
    py=Path('sql_env/Scripts/python.exe')
    if not py.exists():
        subprocess.run([sys.executable,'-m','venv','--without-pip','sql_env'],check=True)
    prefix=[sys.executable,'-m','pip','--python',str(py),'--disable-pip-version-check']
    subprocess.run(prefix+['install','--index-url','https://pypi.org/simple','--only-binary=:all:','--no-deps','--no-compile','--quiet','--report','tmp/sql_report.json','duckdb==1.4.4'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
    report=json.loads(Path('tmp/sql_report.json').read_bytes())
    for pkg in report['install']:
        info=pkg['download_info']['archive_info']
        Path('summaries/sql_dependency.json').write_text(json.dumps(dict(name='duckdb',version='1.4.4',hashes=info['hashes'])))
subprocess.run([str(py),'-m','mosaic19.protocol.spider'],check=True)
