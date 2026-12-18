"""Compare joint and independently trained diagonal supports on identical documents."""
import csv
import json
import sys
from pathlib import Path
from .analyze import paired


def compare(log):
    a,b=log['trained'],log['trained_diagonal']
    assert log['args']['diagonal_control'] and log['args']['refit'] is None
    out=dict(name=Path(log['path']).stem,dev=log['inputs']['dev']['sha256'],
             docs=len(a['docs']),shared_params=log['trainable'],diag_params=log['diag_trainable'],
             payload=sum(log['payload'].values()),shared_s=log['train_seconds'],diag_s=log['diag_seconds'])
    for i,metric in [(2,'moe'),(0,'expert')]:
        key=metric+'_nmse'
        lo,hi=paired(b['docs'],a['docs'],index=i)
        out.update({metric+'_'+field:value for field,value in dict(
            shared=a[key],disabled=log['trained_no_sharing'][key],separate=b[key],
            delta=a[key]-b[key],lo=lo,hi=hi,
            wins=sum(a['docs'][k][i]<b['docs'][k][i] for k in b['docs'])).items()})
    return out


if __name__=='__main__':
    rows=[compare(json.loads(path.read_text(encoding='utf8')))
          for path in sorted(Path(sys.argv[1]).glob('bank_*_diag*_q4x*.json'))]
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
