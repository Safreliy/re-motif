"""Create plans for the preregistered exact III transport, excluding test access from source."""
import json
from pathlib import Path
import sys
from gpu_plan import DIGEST

def write(root):
    for stage,name,k in [('source','i01',None),('test','x02',100),('test','x03',20)]:
        config=dict(root=name,stage=stage,seeds=list(range(5)),steps=1000,batch=64)
        plan=dict(manifest=DIGEST,jobs=[],prefix=config,extension='9b13fe6')
        if k is not None:
            config.update(source='i01',steps=200,batch=128,k=k)
            plan.update(freeze_commit='805de88',test_sha256='20346045392ef322f8596d20171270aa29cdd4dee1f817f7f8646c3d87bdb086')
        (root/(name+'.ready')).write_text(json.dumps(plan))


if __name__=='__main__':
    write(Path(sys.argv[1]))
