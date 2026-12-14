"""Negative checks on in-memory copies. Published files stay unchanged."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from audit_decisions import audit


def test(root):
    path=root/'docs/mosaic5/codec/manifest.json'
    original=path.read_bytes()
    read=Path.read_bytes
    for count in (0,2):
        manifest=json.loads(original)
        cpu=manifest['plans']['t500m3']['cpu']
        assert cpu['summary']['changed']==cpu['methods']['local_static']['changed']==1
        cpu['summary']['changed']=cpu['methods']['local_static']['changed']=count
        modified=json.dumps(manifest).encode()
        with patch.object(Path,'read_bytes',lambda p: modified if p==path else read(p)):
            try:
                audit(root)
            except ValueError as exc:
                if exc.args != (('t500m3','cpu',None,'mismatch count'),):
                    raise
                print('rejected',count)
            else:
                raise AssertionError('accepted incorrect mismatch count')
    assert original==path.read_bytes()


if __name__=='__main__':
    test(Path(sys.argv[1]))
