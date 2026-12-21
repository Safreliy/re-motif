"""Verify all 2304 source matrices and scales against bounded public headers and S inventory.

python -B mosaic22/audit/e02_shapes.py "$ORCH_SWARM_REF" mosaic22/results/GPU-INV-weights.json
Requires the public metadata cache from headers.py. Only JSON headers may be fetched.
"""
import json
from pathlib import Path
import sys
from check_s import require, sha

HEADERS = {
    11: "c65af3784d892c5c867f578ea1942c79ca99b9de9d28feb8a817703e1fe091b0",
    12: "8f7daffbfb11eb39890ac4d5143fd604d06692d28f081130cdb6859cad72b7c7",
    21: "954a0e442e7b8c67fa46c98090eabca622166b0bf983fd956aa3ff5169c772d8",
    31: "eceb0362a04bc1550f023289b54a75bd075b2aadff20c9db000ec76022559ef1",
}
INVENTORY = '5f46c2f144acf89cc4c694aa5f1551af76162bec9bf8026198282876b13cf1eb'


def check(ref, inv):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'c_spec'))
    from mtp_audit import header, checked, INDEX_SHA, REVISION
    mapping = json.loads(checked(ref/'e22_model.safetensors.index.json', INDEX_SHA))['weight_map']
    metadata = json.loads((ref/'e22_meta_fp8').read_bytes())
    require(metadata['sha']==REVISION, 'revision')
    files = {f['rfilename']:f for f in metadata['siblings']}
    inventory = json.loads(checked(inv, INVENTORY))
    host = {Path(f['path']).name:f for b in inventory['batches'] for f in b['files']}
    headers = {}
    for part, digest in HEADERS.items():
        name = f'model-{part:05d}-of-00033.safetensors'
        require(host[name]['sha256']==files[name]['lfs']['sha256']
                and host[name]['bytes']==files[name]['size'], name)
        file = ref/f'e22_h{part}'
        if not file.exists():
            raw = header(name,None)
            require(sha(raw)==digest, 'remote header')
            file.write_bytes(raw)
        headers[name] = json.loads(checked(file,digest))
    for layer in (0,20,39):
        prefix = f'model.language_model.layers.{layer}.mlp.experts.'
        keys = set()
        for expert in range(256):
            for role in ('gate','up','down'):
                rows,cols = (2048,512) if role=='down' else (512,2048)
                for suffix,dtype,shape,size in [('', 'F8_E4M3',[rows,cols],1048576),
                                               ('_scale_inv','F32',[rows//128,cols//128],256)]:
                    k = f'{prefix}{expert}.{role}_proj.weight{suffix}'
                    rec = headers[mapping[k]][k]
                    start,end = rec['data_offsets']
                    require(rec['dtype']==dtype and rec['shape']==shape and end-start==size,k)
                    keys.add(k)
        require(len(keys)==1536 and keys=={k for k in mapping if k.startswith(prefix)},'layer keys')
        print(layer,'768 F8_E4M3 matrices + 768 F32 scales verified')


if __name__ == '__main__':
    check(*map(Path,sys.argv[1:]))
