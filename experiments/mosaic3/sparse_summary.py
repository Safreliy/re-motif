"""Summarise GPU deployment timings without pooling heterogeneous tasks or methods."""
import json
from pathlib import Path
from statistics import median


def timing(measurement):
    samples = measurement['ms']
    assert len(samples)==5 and all(x>0 for x in samples)
    return dict(median_us=1000*median(samples),min_us=1000*min(samples),max_us=1000*max(samples))


def build(root):
    sparse,packed=[json.loads((root/(name+'.json')).read_bytes()) for name in ('sparse','packed')]
    assert sparse['groups'].keys()==packed['groups'].keys()
    assert sparse['bench'].keys()==packed['bench'].keys()
    assert len(sparse['groups'])==400 and len(sparse['bench'])==8
    out={}
    for which,data in [('sparse',sparse),('packed',packed)]:
        rows=list(data['groups'].values())
        out[which]=dict(max_abs=max(r['max_abs'] for r in rows),
                        mean_abs=sum(r['mean_abs'] for r in rows)/len(rows),
                        changed=sum(r['changed'] for r in rows),
                        n=800000,compile_s=data['compile_s'],
                        changes_by_group={k:r['changed'] for k,r in data['groups'].items() if r['changed']})
    out['timings']={}
    for cell,b in packed['bench'].items():
        a=sparse['bench'][cell]
        summary=dict(bytes={k:a[k+'_bytes'] for k in ('dense','sparse')},batches={},
                     assembly={k:timing(a['decode_'+k]) for k in ('dense','sparse')})
        summary['bytes']['packed']=b['bytes']
        summary['assembly']['packed']=timing(b['encode_and_upload'])
        for n in ('1','32','256','500'):
            row=b[n]
            block={k:timing(row[k]) for k in ('eager','packed','sparse')}
            block['graph']=timing(row['dense_graph']['replay'])
            block['graph_capture_s']=row['dense_graph']['capture_s']
            block['packed_vs_graph_speedup']=block['graph']['median_us']/block['packed']['median_us']
            block['packed_vs_eager_speedup']=block['eager']['median_us']/block['packed']['median_us']
            block['packed_vs_sparse_speedup']=block['sparse']['median_us']/block['packed']['median_us']
            block['changed']=row['changed']
            block['max_abs']=row['max_abs']
            summary['batches'][n]=block
        out['timings'][cell]=summary
    return out


if __name__=='__main__':
    print(json.dumps(build(Path(__file__).resolve().parents[2]/'docs/mosaic3/operator'),indent=1))
