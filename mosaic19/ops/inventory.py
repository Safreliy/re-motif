import json
from pathlib import Path
from collections import defaultdict
import re
meta=json.loads(Path('meta.json').read_bytes())
sizes={x['rfilename']:x['size'] for x in meta['siblings']}
index=json.loads(Path('model/model.safetensors.index.json').read_bytes())['weight_map']
layers=defaultdict(set)
for k,n in index.items():
    m=re.match(r'model.language_model.layers.(\d+)\.',k)
    if m: layers[int(m[1])].add(int(n.split('-')[1]))
total=sum(v for k,v in sizes.items() if k.endswith('.safetensors'))
out=dict(total=total,layers={k:sorted(v) for k,v in sorted(layers.items())})
Path('summaries/layers.json').write_text(json.dumps(out))
