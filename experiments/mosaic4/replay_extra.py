"""Same-device repeat for the full predictions of changed jobs outside t100."""
import json
import time
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import torch
import codec
import controls
import graph


def classifier(m):
    kind=m["kind"]
    if kind=="dag1":
        program=graph.Program(m["lib"],[m["map"]]).cuda()
        w,h=m["w"].cuda(),m["head"].cuda()
        return lambda b:graph.predict(program(b,w)[0],h)
    if kind=="head_only":
        h=m["head"].cuda()
        return lambda b:graph.predict(controls.flat_features(b),h)
    if kind=="linear_q4":
        v=m["q4"]
        q=torch.stack((v&15,v>>4),dim=1).reshape(3072,-1)
        args=((q^8).to(torch.int8).sub_(8).cuda(),m["scale"].cuda(),m["bias"].cuda())
        return lambda b:controls.predict_q4(b,*args)
    if kind=="cnn":
        net=controls.cnn(len(m["classes"])).to("cuda",memory_format=torch.channels_last)
        net.load_state_dict(m["weights"])
        return net.eval()
    raise ValueError(kind)


@torch.no_grad()
def replay(bank,manifest,take):
    path=Path(__file__).with_name("changed.zip")
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise ValueError("TF32 must be off")
    tic=time.perf_counter()
    done=[]
    with ZipFile(path) as z:
        for entry in json.loads(z.read("cases.json")):
            spec=manifest[entry["task"]]
            x,_=take(bank,spec,spec["test"],"test")
            model={}
            for name in entry["paths"].values():
                raw=z.read(name)
                if sha256(raw).hexdigest()+".nm4"!=name:
                    raise ValueError(name)
                model.update(codec.unpack(raw))
            if "library" in model and model["library"].hex()+".nm4"!=entry["paths"]["shared"]:
                raise ValueError("Library mismatch")
            if model["classes"]!=spec["classes"]:
                raise ValueError("Label order mismatch")
            infer=classifier(model)
            y=torch.cat([infer(b).argmax(1) for b in x.split(512)]).cpu().tolist()
            h=sha256(bytes(y)).hexdigest()
            done.append(dict(task_sha=entry["paths"]["task"][:-4],n=len(y),
                             predictions=[y[i] for i in entry["idx"]],sha256=h,same=h==entry["pred_sha"]))
    return dict(records=done,seconds=time.perf_counter()-tic,device=torch.cuda.get_device_name(),
                archive_sha256=sha256(path.read_bytes()).hexdigest(),torch=str(torch.__version__))
