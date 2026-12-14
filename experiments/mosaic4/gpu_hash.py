"""Fingerprint the exact standalone working directory, without including archives."""
import hashlib
from pathlib import Path


def hashes(root):
    names = ['trainer.py','runner.py','gpu_graph.py','gpu_check.py','controls.py','data.py',
             'search.py','library.py','graph.py','graph_modes.py','manifest.json']
    names += [f'{key}/{i:05}.pt' for key in ('f01','h01') for i in range(10)]
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


if __name__=='__main__':
    for name,digest in hashes(Path('.')).items():
        print(digest,name,sep='  ')
