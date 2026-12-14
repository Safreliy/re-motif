"""Assemble offline reader input directly from the MB51 archive and raw traces."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
import codec
import codec_archive
import data
from diagnostics import orders, permute

LABELS = {
    "c10": "Ландшафты|облако|лес|гора|равнина|море",
    "c11": "Крупные травоядные|верблюд|крупный рогатый скот|шимпанзе|слон|кенгуру",
    "c12": "Млекопитающие среднего размера|лиса|дикобраз|опоссум|енот|скунс",
    "c13": "Беспозвоночные|краб|омар|улитка|паук|червь",
    "c14": "Люди|младенец|мальчик|девочка|мужчина|женщина",
    "c15": "Рептилии|крокодил|динозавр|ящерица|змея|черепаха",
    "c16": "Мелкие млекопитающие|хомяк|мышь|кролик|землеройка|белка",
    "c17": "Деревья|клён|дуб|пальма|сосна|ива",
    "c18": "Транспорт I|велосипед|автобус|мотоцикл|пикап|поезд",
    "c19": "Транспорт II|газонокосилка|ракета|трамвай|танк|трактор",
    "c10all": "CIFAR-10|самолёт|автомобиль|птица|кошка|олень|собака|лягушка|лошадь|корабль|грузовик"
}


def ascii64(x):
    return b64encode(x).decode("ascii")


def examples(y, pred):
    """First correct, first incorrect, preserving up to two distinct labels each."""
    result = []
    for ok in (True,False):
        seen = set()
        for j in np.flatnonzero((pred==y)==ok):
            if y[j] not in seen:
                result.append(int(j))
                seen.add(y[j])
                if len(seen)==2:
                    break
    return result


def reference(m, rgb):
    x = ((torch.from_numpy(rgb).float()-127.5)/127.5).requires_grad_()
    z = m(x)
    grad, = torch.autograd.grad(z.max(1).values.sum(), x)
    channels = grad.flatten(1).abs().argmax(1)
    result = []
    with torch.no_grad():
        variants = dict(base=z,rb=m(x.flip(1)),gray=m(x.mean(1,keepdim=True).expand_as(x)))
        for k,order in orders().items():
            variants[k]=m(permute(x,order))
        for j,k in enumerate(channels):
            result.append(dict(index=int(k), gradient=float(grad[j].flatten()[k]),
                scores={name:v[j].tolist() for name,v in variants.items()}))
    return result


def build(args):
    specs = json.loads(args.splits.read_bytes())["tasks"]
    banks = {}
    tasks = {}
    images = {}
    with zipfile.ZipFile(args.archive) as src:
        candidates = json.loads(src.read("index.json"))
        for method in args.methods:
            for row in candidates:
                r = row["meta"]
                if (r["method"],r["bank"],r["support"],r["k"]) != (method,0,0,100):
                    continue
                assert r["split"] == args.split
                task = r["task"]
                spec = specs[task]
                domain = spec["dataset"]
                if domain not in images:
                    images[domain] = data.read(getattr(args,domain),domain)[0][
                        "train" if args.split=="validation" else "test"]
                raw = (args.raw/row["raw"]).with_suffix(".npz")
                assert codec_archive.sha(raw.read_bytes())==r["npz_sha"]
                with np.load(raw) as dataz:
                    ids, y, pred, logits = (dataz[k] for k in ("example_id","y","pred","logits"))
                if args.split=="validation":
                    np.testing.assert_array_equal(ids,np.concatenate(spec["hold"]))
                if task not in tasks:
                    title,*labels=LABELS[task].split("|")
                    assert len(labels)==len(spec["classes"])
                    chosen = examples(y,pred)
                    tasks[task]=dict(title=title,labels=labels,classes=spec["classes"],
                        maps={},examples=[dict(row=j,id=int(ids[j]),truth=int(y[j]),
                        rgb=ascii64(images[domain][ids[j]].tobytes())) for j in chosen])
                block=tasks[task]
                chosen=[q["row"] for q in block["examples"]]
                assert ids[chosen].tolist()==[q["id"] for q in block["examples"]]
                assert y[chosen].tolist()==[q["truth"] for q in block["examples"]]
                bank,private=codec_archive.read_map(src,row)
                banks[row["bank"]]=ascii64(bank)
                m=codec.decode(bank,private)
                refs=reference(m,images[domain][ids[chosen]])
                assert method not in block["maps"]
                block["maps"][method]=dict(bank=row["bank"],sha=row["task"],task=ascii64(private),
                    ref=refs,raw=row["raw"],gpu=pred[chosen].tolist(),logits=logits[chosen].tolist())
    assert tasks and all(set(t["maps"])==set(args.methods) for t in tasks.values())
    tasks=dict(sorted(tasks.items(),key=lambda pair:(pair[0]=="c10all",pair[0])))
    return dict(tasks=tasks,banks=banks,split=args.split,orders=orders(),methods=args.methods)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--methods",nargs="+",default=["grow","static"])
    parser.add_argument("--split",choices=["validation","test"],default="validation")
    parser.add_argument("--splits",type=Path,default=Path("docs/mosaic5/splits.json"))
    parser.add_argument("--c100",type=Path,required=True)
    parser.add_argument("--c10",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(2)
    payload=build(args)
    args.output.write_text(json.dumps(payload,ensure_ascii=False,separators=(",",":")))
