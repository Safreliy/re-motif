import zipfile,json
z=zipfile.ZipFile('../fiqa.zip')
ids={line.decode().split('\t')[0] for line in z.open('fiqa/qrels/train.tsv')}
with open('sample.jsonl','w',encoding='utf8') as f:
 for r in map(json.loads,z.open('fiqa/queries.jsonl')):
    if r['_id'] in ids: print(json.dumps(r),file=f)
