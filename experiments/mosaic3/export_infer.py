"""Run a saved NM3 or quantized graph. Requires NumPy, optionally Pillow for user images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
if __package__:
    from .export_quant import qunpack
    from .export import compile_graph,image_input,predict,pool_grid
else:
    from export_quant import qunpack
    from export import compile_graph,image_input,predict,pool_grid


def infer(model,images):
    """Only pixel arrays are passed to the model. IDs and labels are used outside it."""
    if images.ndim!=4 or images.dtype!=np.uint8 or images.shape[1] not in (1,3):
        raise ValueError("Expected NCHW uint8 with one or three channels")
    x=image_input(images,model["W"])
    logits=predict(compile_graph(model),x)
    return model["class_ids"][logits.argmax(1)],logits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--map",type=int,default=0,help="0-based task index inside the bundle")
    parser.add_argument("--sha256",help="Require an exact file digest")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--image",type=Path,help="Image with the same geometry as training inputs")
    mode.add_argument("--id",type=int,help="0-based record ID in the original dataset")
    parser.add_argument("--data",type=Path)
    parser.add_argument("--dataset",choices=("cifar","mnist","fashion"))
    parser.add_argument("--official",action="store_true",help="Use test records, otherwise train")
    opts=parser.parse_args()
    payload=opts.file.read_bytes()
    digest=sha256(payload).hexdigest()
    if opts.sha256 and opts.sha256.lower()!=digest:
        parser.error("Unexpected file hash")
    models=qunpack(payload)
    if opts.map<0 or opts.map>=len(models):parser.error("Invalid map index")
    model=models[opts.map]
    result={k:model[k] for k in ("W","L","K","M","C","hier","route","train_head")}
    result.update(sha256=digest,bytes=len(payload),maps=len(models),map_index=opts.map,
                  class_ids=model["class_ids"].tolist(),pool=pool_grid(model["W"]))
    if opts.image is not None:
        from PIL import Image
        with Image.open(opts.image) as im:
            raw=np.asarray(im.convert("RGB"),np.uint8).transpose(2,0,1)[None]
    elif opts.id is not None:
        if opts.data is None or opts.dataset is None:
            parser.error("Use --id with --data and --dataset")
        if __package__:from . import data
        else:import data
        x,y,_=data.raw(opts.data,opts.dataset,opts.official)
        if not 0<=opts.id<len(x):parser.error("ID outside dataset")
        raw=x[opts.id:opts.id+1]
    else:
        print(json.dumps(result,indent=2))
        return
    ids,scores=infer(model,raw)
    result.update(prediction=int(ids[0]),logits=scores[0].tolist())
    if opts.id is not None:
        result.update(record=opts.id,label=int(y[opts.id]),split="test" if opts.official else "train")
        if result["label"] not in result["class_ids"]:
            result["warning"]="Ground truth is outside the task's class set"
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
