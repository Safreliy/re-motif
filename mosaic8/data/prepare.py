"""Create deterministic retrieval data from the two pinned public archives."""
import argparse
import hashlib
import json
import re
import tarfile
import zipfile
from collections import defaultdict
from html import unescape
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    with p.open(encoding="utf8") as f:
        yield from map(json.loads, f)


def write(p, records):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        n = 0
        for r in records:
            print(json.dumps(r, ensure_ascii=False, separators=(",", ":")), file=f)
            n += 1
    tmp.replace(p)
    print(p, n, digest(p), flush=True)



def fiqa(root, out):
    path = root / "fiqa.zip"
    if digest(path) != "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02":
        raise ValueError(path)
    with zipfile.ZipFile(path) as z:
        def docs():
            for d in map(json.loads, z.open("fiqa/corpus.jsonl")):
                key = str(d["_id"])
                yield dict(id=key, page=key, text=(d["title"]+" "+d["text"]).strip())
        write(out/"docs.jsonl", docs())
        queries = {str(q["_id"]): q["text"] for q in map(json.loads, z.open("fiqa/queries.jsonl"))}
        for split in ["train", "dev"]:
            pos = defaultdict(list)
            for line in z.read("fiqa/qrels/"+split+".tsv").decode().splitlines()[1:]:
                q,d,s = line.split()
                if int(s)>0:
                    pos[q].append(d)
            write(out/(split+".jsonl"), (dict(id=q, text=queries.pop(q), lang="en", family=q, pos=p, neg=[]) for q,p in pos.items()))
        write(out/"test.jsonl", (dict(id=q,text=t,lang="en",family=q) for q,t in queries.items()))


def clean(s):
    return " ".join(unescape(re.sub("<[^>]+>", "", re.sub(r"</(?:td|p|li|pre|div|th|dt|dd|tr)>", " ", s))).split())


def chunks(page, html):
    title = clean(html.split("<title>")[1].split("</title>")[0])
    body = html.split('class="navheader">')[-1].split('</div>',1)[-1].split('<div class="navfooter"')[0]
    parts = re.split(r'<h[1-6]\b[^>]*>(.*?)</h[1-6]>', body, flags=re.S)
    i = 0
    for heading,section in zip([""]+parts[1::2],parts[::2]):
        sub = clean(heading)
        prefix = title + (" | "+sub if sub and sub != title else "")
        words = clean(section).split()
        for offset in range(0,len(words),110):
            yield dict(id=f"{page}#{i}", page=page, text=prefix+"\n"+" ".join(words[offset:offset+125]))
            i += 1
            if offset + 125 >= len(words):
                break
    if not i:
        yield dict(id=page+"#0",page=page,text=title)


def pg(root, out):
    path = root / "postgresql-17.12-docs.tar.gz"
    if digest(path) != "fa884e085a43ed044fcddbe4cc0ac24018f4b8680353d34c501ae84e76e88a49":
        raise ValueError(path)
    with tarfile.open(path) as t:
        write(out/"docs.jsonl", (r for m in t if m.name.endswith(".html")
              for r in chunks(m.name.split("/")[-1], t.extractfile(m).read().decode())))
    write(out/"diag.jsonl", (dict(id=q["id"], text=q["query_ru"], lang="ru", family=q["id"],
          pos=[q["expected_page"].split("/")[-1]], neg=[q["contrast_page"].split("/")[-1]])
          for q in rows(Path(__file__).with_name("pg17-ru-diagnostic.jsonl"))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    fiqa(args.root, args.out/"fiqa")
    pg(args.root, args.out/"pg")
