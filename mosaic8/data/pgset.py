"""Construct synthetic supervision independently of the test topics."""
import argparse
import hashlib
import random
import re
from pathlib import Path

from mosaic8.data.prepare import rows, write

HERE = Path(__file__).parent

OBJECTS = {
    "aggregate": ("агрегатную функцию", "aggregate function"),
    "cast": ("преобразование между типами", "cast between types"),
    "conversion": ("конверсию кодировок", "encoding conversion"),
    "domain": ("домен значений", "domain"),
    "language": ("процедурный язык", "procedural language"),
    "opclass": ("класс операторов", "operator class"),
    "operator": ("оператор", "operator"),
    "opfamily": ("семейство операторов", "operator family"),
    "rule": ("правило перезаписи", "rewrite rule"),
    "statistics": ("объект расширенной статистики", "extended statistics object"),
    "tablespace": ("табличное пространство", "tablespace"),
    "transform": ("преобразователь процедурного языка", "transform"),
    "publication": ("публикацию логической репликации", "logical replication publication"),
    "subscription": ("подписку логической репликации", "logical replication subscription"),
    "policy": ("политику защиты строк", "row security policy"),
    "trigger": ("обычный триггер на таблице", "table trigger"),
}
VERBS = {"create": ("создать", "create"), "drop": ("удалить","drop"), "alter":("изменить","alter")}


def pairs(split, family, page, other, ru, en, source="synthetic"):
    key = hashlib.sha256(en.encode()).hexdigest()[:12]
    for lang, text in [("ru",ru), ("en",en)]:
        yield dict(id=f"pg-{split}-{key}-{lang}", family=family, lang=lang, text=text,
                   pos=[page+".html"], neg=[other+".html"], source=source)


def manual(split):
    for s in (HERE/(split+".txt")).read_text(encoding="utf8").splitlines():
        if s.strip():
            family,page,other,text = s.split(" ",3)
            yield from pairs(split, family, page, other, *text.split("|"))


def training(pages):
    yield from manual("train")
    for obj,(ru,en) in OBJECTS.items():
        choices = {v:"sql-"+v+obj for v in VERBS if "sql-"+v+obj in pages}
        for v,page in choices.items():
            a,b = VERBS[v]
            other = next(p for p in choices.values() if p != page)
            yield from pairs("train", obj, page, other,
                f"Какой командой можно {a} {ru}?",f"What SQL statement lets me {b} a {en}?")
            yield from pairs("train", obj, page, other,
                f"Покажите синтаксис SQL для операции «{a} {ru}»",f"Syntax and examples to {b} the {en} using SQL")
    catalogs = sorted(p for p in pages if p.startswith("catalog-pg-"))
    for i,p in enumerate(catalogs):
        name = p[8:].replace("-","_")
        other = catalogs[i-1]
        yield from pairs("train","catalogs",p,other,
            f"Что означают поля системного каталога {name}?",f"What do the columns of {name} represent?")
        yield from pairs("train","catalogs",p,other,
            f"Где описана структура {name} и типы столбцов?",f"Need the schema and column types for {name}")


def build(out):
    pages = {d["page"][:-5] for d in rows(out/"docs.jsonl")}
    seen = set()
    for split,qs in [("diag",list(rows(out/"diag.jsonl"))),
                     ("dev",list(manual("dev"))), ("train",list(training(pages)))]:
        refs = {p[:-5] for r in qs for p in r["pos"]+r["neg"]}
        if refs-pages or refs & seen:
            raise ValueError((refs-pages, refs & seen))
        seen.update(refs)
        if len({q["id"] for q in qs}) != len(qs) or len({q["text"] for q in qs}) != len(qs):
            raise ValueError("duplicate")
        if split == "train":
            random.Random(808).shuffle(qs)
        if split != "diag":
            write(out/(split+".jsonl"),qs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/pg"))
    build(parser.parse_args().out)
