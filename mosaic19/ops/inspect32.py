from .early import *
p=raw('model-00032-of-00033.safetensors')
with p.open("rb") as f:
    h,start=header(f)
tok=Tokenizer.from_file('model/tokenizer.json')
tokens=set()
for split,n in [('train',8),('calibration',4),('dev',4)]:
    for row in Path('data',split+'.jsonl').read_text().splitlines()[:n]:
        tokens.update(tok.encode(json.loads(row)['text'],add_special_tokens=False).ids[:256])
print(len(tokens),max(tokens),sorted(tokens)[-15:],p.stat().st_size)
for k,r in h.items():
    if k.startswith((BASE+'layers.0.',BASE+'embed_tokens.')):
        print(k,r['dtype'],r['shape'],[start+i for i in r['data_offsets']])
