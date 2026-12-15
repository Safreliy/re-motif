"""Exploratory stress test on dev only. Counterbalance question placement in a fixed context."""
import argparse
import json
from pathlib import Path

from mosaic8.search.evaluate import read,evaluate
from mosaic8.search.index import load_index,sha


CONTEXT = {
    ("pg","ru"): (
        "Готовлю ответ коллегам, которые недавно перешли на PostgreSQL 17. Мы обсуждаем поведение "
        "базы на тестовом стенде и хотим свериться с руководством. Поиск в интернете дал несколько "
        "примеров для старых версий, но там нет объяснения, при каких условиях эти примеры работают. "
        "В лаборатории воспроизводить всё с нуля сейчас неудобно. Нужна ссылка на конкретный раздел "
        "официальной документации, желательно с описанием ограничений или небольшим примером. "
        "Код приложения и структура таблиц в этом случае значения не имеют."),
    ("pg","en"): (
        "I am preparing a reply for a team that has recently moved to PostgreSQL 17. We are discussing "
        "a database behavior on a staging server and would like to check it against the manual. A web "
        "search turned up several examples from older versions without explaining the conditions under "
        "which they work. Reproducing everything in the lab is difficult at the moment. I need a link "
        "to the relevant section of the official documentation, preferably including limitations or "
        "an example. The application code and table layout do not matter here."),
    ("fiqa","en"): (
        "I have been trying to make sense of this topic by reading examples and discussions that I "
        "found online. Different people seem to be making different assumptions and I am having a "
        "hard time telling which details actually matter. I would like to understand the general "
        "principle well enough to explain it to somebody else using a simple example. I am especially "
        "interested in answers that make the underlying assumptions clear and explain the reasoning "
        "in ordinary language. My question is about how this works in practice."),
}


def extend(domain,queries,placement):
    for q in queries:
        text = q["text"]
        if placement!="short":
            context = CONTEXT[domain,q["lang"]]
            text = text+" "+context if placement=="first" else context+" "+text
        yield dict(q,text=text)


def run(args):
    import numpy as np
    from transformers import AutoTokenizer
    from mosaic8.train.__main__ import load_model,encode,save_json
    from mosaic8.train import apply_map

    domain = args.domain
    data = args.data/domain
    docs,queries = read(data/"docs.jsonl"), read(data/"dev.jsonl")
    d,info = load_index(args.cache/domain,docs)
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model = load_model(args.model,"cuda")
    if args.map:
        apply_map(model,args.map)
    args.out.mkdir(exist_ok=True,parents=True)
    summary = dict(domain=domain,split="dev",queries_sha256=sha(data/"dev.jsonl"),
                   index_sha256=info["sha256"],code_sha256=sha(__file__),
                   map_sha256=sha(args.map) if args.map else None,runs={})
    for placement in ("short","first","last"):
        qs = list(extend(domain,queries,placement))
        counts = np.asarray(list(map(len,tokenizer([q["text"] for q in qs]).input_ids)))
        for limit in ([96] if placement=="short" else [96,256]):
            key = f"{placement}.{limit}"
            out = args.out/(domain+"."+key+".jsonl")
            vectors = encode(model,tokenizer,qs,length=limit)
            metrics = evaluate(docs,qs,d,vectors,out)
            metrics.update(truncated=int((counts>limit).sum()),mean_tokens=float(counts.mean()),
                           max_tokens=int(counts.max()), limit=limit, ranks_sha256=sha(out))
            summary["runs"][key] = metrics
            print(domain,key,metrics)
    save_json(args.out/(domain+".long.json"),summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain",required=True,choices=["pg","fiqa"])
    p.add_argument("--map",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default="../bge-m3")
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--cache",type=Path,default=Path("cache"))
    run(p.parse_args())
