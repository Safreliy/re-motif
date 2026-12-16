"""CPU integration test of checkpoint restoration on a synthetic, temporary corpus."""
import argparse
import contextlib
import io
import json
import shutil
import tempfile
from pathlib import Path

from data import prepare, sha
from freeze import freeze, path_for
from reveal import reveal
from train import read, run


def check(selection, root):
    for split in ("train","valid","test"):
        (root/f"wiki.{split}.raw").write_text(f"= {split} =\n"+split*(500 if split=="train" else 5))
    prepare(root,257,0,130013)
    plan=read(selection)
    for name,r in plan.items():
        cfg=r["config"]
        cfg.update(lr=r["lr"],seed=101,batch=2,steps=8,device="cpu",save=True)
        cfg["model"].update(d=32,seq=8,hidden=32 if name=="narrow" else 96,vocab=257)
        if name.startswith("c_"):
            cfg["model"]["options"].update(interval=2,warmup=2,freeze=7)
        with contextlib.redirect_stdout(io.StringIO()):
            run(cfg,root,path_for(root,name))
    # Duplicate synthetic dev only for a bitwise identity check with restored scores.
    sealed=root/"synthetic"
    sealed.mkdir()
    for ext in (".idx",".bin"):
        shutil.copyfile(root/("dev"+ext),sealed/("sealed"+ext))
    files={f.name:sha(f) for f in sealed.iterdir()}
    n=(root/"dev.bin").stat().st_size//2-1
    manifest=dict(version=2,files=files,data_sha256=sha(root/"data.json"),n_tokens=n,docs=[dict(n_tokens=n)])
    (sealed/"manifest.json").write_text(json.dumps(manifest))
    digest=freeze(root,list(plan),sealed,root/"freeze.json")
    with contextlib.redirect_stdout(io.StringIO()):
        reveal(root,sealed,root/"freeze.json",digest)
    for name in plan:
        expected=json.loads((root/name/"metrics.jsonl").read_text().splitlines()[-2])
        if read(root/name/"sealed.jsonl")["docs"]!=expected["docs"]:
            raise ValueError(name)
    print("Identical document scores after checkpoint restoration:",len(plan))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("selection",type=Path,help="JSON produced by lr_check.py for 14 d256 architectures")
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        check(args.selection,Path(d))
