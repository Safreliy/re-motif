"""Generate queue records locally. Transfer only after deploying modules."""
from pathlib import Path
import json
limits={11:561210752,12:269407328,31:5108776,32:2078604824,33:47417912}
def enqueue(i,timeout,command,requires=None):
    job=dict(argv=[timeout,"mosaic19.ops.partial",*("mosaic19."+command).split()],limits=limits,requires=requires)
    Path(f"scratch/{i}.job").write_text(json.dumps(job))
enqueue(101,600,"model19.capture")
enqueue(102,300,"geometry --layer 0",101)
enqueue(103,600,"bank.run",101)
enqueue(104,300,"composition.bench --layer 0 --reps 7",101)
enqueue(105,300,"controls --layer 0",101)
enqueue(106,180,"inference.run --depth 1 --tag layer0",101)
enqueue(107,300,"adapters.pilot runs/bank/L00_K064_S2_R0.pt --out summaries/D00.jsonl",103)
enqueue(108,100,"adapters.catalog runs/bank/L00_K064_S2_R0.pt --out summaries/Dcat.json",103)
enqueue(109,180,"composition.fit runs/bank/L00_K064_S2_R0.pt",103)
enqueue(110,900,"bank.grid size",103)
enqueue(111,900,"bank.grid links",103)
for i in (102,103,104,105,107,108,109,110,111):
    path=Path(f'scratch/{i}.job')
    job=json.loads(path.read_text())
    job['limits'].pop("32")
    if job['requires']==101: job['requires']="008"
    path.write_text(json.dumps(job))
