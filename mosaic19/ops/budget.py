"""Capture the CSV from the installed inventory CLI without redirecting outside the job."""
import subprocess,sys
from pathlib import Path

if __name__=='__main__':
    dst=Path('summaries/infer_budget.csv')
    with dst.with_suffix('.tmp').open('wb') as handle:
        subprocess.run([sys.executable,'-m','mosaic19.inference.budget','model'],stdout=handle,check=True)
    dst.with_suffix('.tmp').replace(dst)
