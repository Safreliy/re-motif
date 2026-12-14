"""Build an offline atlas, choosing examples by original position within class and outcome."""
from base64 import b64encode,b64decode
from hashlib import sha256
from struct import pack as binary
from zlib import crc32, compress
import numpy as np
from bits import count
from export_replay import classes, pack, unpack, reproduce


COARSE = ("Водные млекопитающие|Рыбы|Цветы|Посуда|Фрукты и овощи|Электроприборы|Мебель|Насекомые|"
          "Крупные хищники|Сооружения|Пейзажи|Крупные млекопитающие|Средние млекопитающие|"
          "Беспозвоночные|Люди|Рептилии|Мелкие млекопитающие|Деревья|Транспорт I|Транспорт II").split("|")
FINE = ("яблоко|аквариумная рыба|младенец|медведь|бобр|кровать|пчела|жук|велосипед|бутылка|"
        "миска|мальчик|мост|автобус|бабочка|верблюд|банка|замок|гусеница|корова|"
        "стул|шимпанзе|часы|облако|таракан|диван|краб|крокодил|чашка|динозавр|"
        "дельфин|слон|камбала|лес|лиса|девочка|хомяк|дом|кенгуру|клавиатура|"
        "лампа|газонокосилка|леопард|лев|ящерица|омар|мужчина|клён|мотоцикл|гора|"
        "мышь|гриб|дуб|апельсин|орхидея|выдра|пальма|груша|пикап|сосна|"
        "равнина|тарелка|мак|дикобраз|опоссум|кролик|енот|скат|дорога|ракета|"
        "роза|море|тюлень|акула|землеройка|скунс|небоскрёб|улитка|змея|паук|"
        "белка|трамвай|подсолнух|сладкий перец|стол|танк|телефон|телевизор|тигр|трактор|"
        "поезд|форель|тюльпан|черепаха|шкаф|кит|ива|волк|женщина|червь").split("|")
LABELS = dict(cifar=FINE, mnist=list("0123456789"),
              fashion="футболка|брюки|пуловер|платье|пальто|сандалия|рубашка|кроссовок|сумка|ботильон".split("|"))


def title(r):
    return (f'{r["task"]} · {COARSE[r["task"]]}' if r["dataset"]=="cifar"
            else {"mnist":"Fashion → MNIST", "fashion":"MNIST → Fashion"}[r["dataset"]])


def png_url(a):
    """Encode original uint8 pixels as a lossless PNG for the offline report."""
    c, h, w = a.shape
    def chunk(tag, payload):
        return binary(">I", len(payload))+tag+payload+binary(">I", crc32(tag+payload))
    raw = b"".join(b"\0"+row.tobytes() for row in a.transpose(1,2,0))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", binary(">IIBBBBB",w,h,8,2 if c==3 else 0,0,0,0))
            + chunk(b"IDAT", compress(raw, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64,"+b64encode(data).decode("ascii")


def library_id(m,binary_map):
    """Fingerprint K, M and the actual bank and definitions independent of W/L/C."""
    return sha256(binary(">HH",m["K"],m["M"] if m["hier"] else 0)+
                  binary_map[32:count(m)["shared"]//8]).hexdigest()


def map_title(row):
    c=row["config"]
    if c.get("family","").startswith("direct_"):
        if row["dataset"]=="cifar":
            return f'Перенос · W{c["W"]} L{c["L"]} · {row["task"]}'
        return "CIFAR → "+{"mnist":"MNIST","fashion":"Fashion"}[row["dataset"]]
    return ("Источник · " if c.get("pretrain") else "")+title(row)


def atlas_record(root, row, m, *, official=False):
    ids = list(classes(root, row["dataset"], max(row["task"],0)))
    m["class_ids"] = ids
    binary_map = pack([m])
    d = unpack(binary_map)[0]
    audit, (images, y, qids, x, scores) = reproduce(root, row, d, m, official=official)
    correct = scores.argmax(1) == y
    examples = []
    for c in range(m["C"]):
        for verdict in (True, False):
            index = np.flatnonzero((y==c)&(correct==verdict))
            if not index.size:
                continue
            i = index[0]
            examples.append(dict(id=int(qids[i]), y=c, raw=png_url(images[i]),
                                 x=x[i].tolist(), logits=scores[i].tolist()))
    size = len(binary_map)
    return dict(**{k:m[k] for k in ("W","L","K","M","C","hier","route","train_head",
                                    "bank","defs","indices","routes","initial_routes","head","bias")},
                id=row["id"], library=library_id(m,binary_map),
                nm3=b64encode(binary_map).decode("ascii"),model_sha=sha256(binary_map).hexdigest(),
                examples=examples, audit=audit, dataset=row["dataset"], official=row["phase"]=="test", method=row["method"], shot=row["shot"], size=size,
                seed=row["seed"], rep=row["rep"], source=bool(row["config"].get("pretrain")),
                direct=row["config"].get("family","").startswith("direct_"),title=map_title(row),
                labels=[LABELS[row["dataset"]][i] for i in ids])


def attach_heads(atlas,folder):
    """Use the four first-support NMH tasks, checked against the archived manifest."""
    import json
    from export_head import unpack as read_heads
    summary=json.loads((folder/"summary.json").read_bytes())
    selected=[m for m in atlas if m["dataset"]=="cifar" and m["method"]=="hl"
              and m["train_head"] and not m["source"] and not m["direct"] and m["shot"]==20]
    if len(selected)!=4 or any(m["seed"]!=200 or m["rep"]!=0 for m in selected):
        raise ValueError("No matching HL library")
    for bits in [32,4]:
        name=f"linear-{bits}.nmh"
        raw=(folder/name).read_bytes()
        if sha256(raw).hexdigest()!=summary["packages"][name]:
            raise ValueError("Unexpected NMH digest")
        heads={tuple(d["class_ids"]):d for d in read_heads(raw)}
        if len(heads)!=4:raise ValueError("Unexpected set of heads")
        for m in selected:
            ids=tuple(unpack(b64decode(m["nm3"],validate=True))[0]["class_ids"])
            h=heads[ids]
            m.setdefault("comparison",{})[bits]=b64encode(raw).decode("ascii")
            for e in m["examples"]:
                x=np.asarray(e["x"],dtype=np.float64)
                e.setdefault("linear",{})[bits]=(x@h["head"]+h["bias"]).tolist()
