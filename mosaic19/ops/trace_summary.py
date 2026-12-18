"""Aggregate prefix error and routed overlap over paired groups."""
from pathlib import Path
import csv,json,sys
root=Path(sys.argv[1])
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['experiment','source','layer','variant','documents','x_nmse','output_nmse','top8_overlap'])
for name in ('propagation','ple_prefix'):
    dataset=json.loads((root/f'ops_{name}.json').read_bytes())
    doc_ids=set(dataset['token_sha_i32'])
    assert len(doc_ids)==8
    groups={}
    for row in dataset['rows']:
        assert str(row['doc']) in doc_ids
        key=(row['layer'],row.get('model',row.get('bits')))
        groups.setdefault(key,[]).append(row)
    for (layer,model),rows in sorted(groups.items()):
        assert len(set(r['doc'] for r in rows))==len(rows)==8
        for domain in ('technical','prose','combined'):
            subset=[r for r in rows if domain=='combined' or (r['doc']>=350000)==(domain=='prose')]
            assert len(subset)==(8 if domain=='combined' else 4)
            def ratio(a,b):
                return sum(r[a] for r in subset)/sum(r[b] for r in subset)
            w.writerow([name,domain,layer,model,len(subset),*map(lambda v:round(v,9),[
                ratio('x_error','x_power'),ratio('error','power'),ratio('overlap','n' if name=='propagation' else 'slots')])])
