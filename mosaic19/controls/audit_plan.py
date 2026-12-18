"""Offline cross-check of calibration manifests and exact packed DP6 bytes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def audit(root,expected=40):
    plan = json.loads((root/'dp_plan.json').read_bytes())
    cal = json.loads((root/'dp_calibration.json').read_bytes())
    capture = json.loads((root/'teacher_all.json').read_bytes())
    teacher = {(r['layer'],r['split']):r for r in capture}
    assert len(teacher)==len(capture)==120
    checks = json.loads((root/'dp_check.json').read_bytes())
    assert set(plan)==set(cal)==set(map(str,range(expected)))
    output = []
    for i in range(expected):
        key = str(i)
        bits = plan[key]
        record = cal[key]
        assert teacher[i,'calibration']['sha256']==record['calibration_sha256']
        assert teacher[i,'calibration']['tokens']==record['n']
        assert record['bits']==bits and len(bits)==256
        assert all(type(q) is int and q in (0,2,3,4,5,6) for q in bits)
        assert Counter(map(str,bits))==record['counts']
        assert record['docs']==['200000','200001','200002','200003'] and record['n']==1024
        assert 0<=record['dropped']<=1024*8
        weights = 3*2048*512*sum(bits)//8
        indexes = 256-bits.count(0)
        scales = indexes*3*2048*512//128*2
        payload = weights+indexes+scales
        assert payload==record['payload'] and 3*payload<=805502976
        item = dict(layer=i,weight_bytes=weights,index_bytes=indexes,scale_bytes=scales,
                    payload=payload,dropped_calibration=record['dropped'],
                    calibration_sha256=record['calibration_sha256'])
        for split in ('calibration','dev'):
            counts = teacher[i,split]['counts']
            assert len(counts)==256 and sum(counts)==8192
            losses = sum(n for n,q in zip(counts,bits) if not q)
            if split=='calibration':
                assert record['dropped']==losses
            else:
                item.update(dropped_dev=losses,dev_sha256=teacher[i,split]['sha256'])
        if key in checks:
            ck = checks[key]
            assert teacher[i,'dev']['sha256']==ck['dev_sha256']
            assert ck['payload']==payload and ck['calibration_sha256']==item['calibration_sha256']
            path = root/f'controls_L{i:02}_allocate_pilot_dev.jsonl'
            row, = [r for r in map(json.loads,path.read_text(encoding='utf8').splitlines())
                    if r['method']=='dp6']
            assert row['bits']==bits and row['sha256']==ck['dev_sha256']
            assert row['calibration_sha256']==item['calibration_sha256']
            assert row['dropped_assignments']==ck['dropped']==item['dropped_dev']
            assert abs(ck['packed_nmse']-row['moe_nmse'])<.001
            item.update(packed_nmse=ck['packed_nmse'],control_nmse=row['moe_nmse'],
                        dropped_dev=ck['dropped'],dev_sha256=row['sha256'])
        output.append(item)
    total = sum(r['payload'] for r in output)
    return dict(plan_sha256=hashlib.sha256((root/'dp_plan.json').read_bytes()).hexdigest(),
                total=total,ratio=805502976*expected/total,
                calibration_dropped=sum(r['dropped_calibration'] for r in output),
                dev_dropped=sum(r['dropped_dev'] for r in output),dev_routes=expected*8192,
                calibration_routes=expected*8192,layers=output)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--expected',type=int,default=40)
    args = parser.parse_args()
    print(json.dumps(audit(args.root,args.expected),indent=2,allow_nan=False))
