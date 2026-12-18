"""Cross-check the full DP6 vs B7 study against K176 and per-layer training manifests."""
import hashlib
import json
from pathlib import Path
import sys
from .verify_network import verify, require


def check(base,update):
    def source(name):
        return update/name if (update/name).exists() else base/name

    def read(name):
        return json.loads(source(name).read_bytes())

    path = source('network_dp176.json')
    net = read(path.name)
    ref = read('network_full176.json')
    out = verify(path,fallback=base,paired_kl=True)
    bits = read('dp_plan.json')
    calibration = read('dp_calibration.json')
    for key,file in [('dp_sha256','dp_plan.json'),('dp_calibration_sha256','dp_calibration.json')]:
        require(net[key]==hashlib.sha256(source(file).read_bytes()).hexdigest(),key)
    captures = {(str(r['layer']),r['split']):r['sha256'] for r in read('teacher_all.json')}
    manifest = read('banks_B7_0_40.json')
    layers = set(map(str,range(40)))
    require(set(bits)==set(calibration)==set(manifest)==layers,'layer sets')
    require(net['configs']==dict(dp6={i:dict(dp=6) for i in layers},
            bank40=ref['configs']['bank40'],b7={i:b['path'] for i,b in manifest.items()}),'variants')
    require(net['sha256']=={**ref['sha256'],**{b['path']:b['sha256'] for b in manifest.values()}}
            and len(net['sha256'])==80,'80 hashes')
    for i,b in manifest.items():
        log = read(f'bank_L{int(i):02d}_B7.json')
        require(log['sha256']==b['sha256']==net['sha256'][b['path']],'B7 digest')
        for split in ('train','calibration','dev'):
            require(log['inputs'][split]['sha256']==captures[i,split],'capture')
        plan = log['dp_plan']
        require(plan['calibration_sha256']==calibration[i]['calibration_sha256']==captures[i,'calibration'],'plan calibration')
        decoded = [0]*256
        for start,end,width in plan['ranges']:
            for j in range(start,end):
                expert = plan['centers'][j]
                require(not decoded[expert] and 2<=width<=6,'invalid center')
                decoded[expert] = width
        require(decoded==bits[i]==calibration[i]['bits'],'DP bit assignment')
    for a,b,n in [(net,ref,17),(net['prose'],ref['prose'],4)]:
        require(len(a['rows'])==len(b['rows'])==n,'length')
        for x,y in zip(a['rows'],b['rows']):
            require(x['token_sha256']==y['token_sha256'] and x['id']==y['id'],'replay')
            for k in ('teacher','bank40'):
                require(x['metrics'][k]==y['metrics'][k],k)
    out['network_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
