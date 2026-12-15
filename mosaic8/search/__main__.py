"""Local BGE-M3 search. Type /domain pg, /domain fiqa, /map pg|fiqa|base or /quit."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from mosaic8.search.evaluate import read
from mosaic8.search.index import load_index, mapped_folder, sha


def token_status(tokenizer,text,limit):
    n = len(tokenizer(text,truncation=False,verbose=False).input_ids)
    if n > limit:
        print(f"Внимание! Запрос содержит {n} токенов при лимите {limit}. "
              "Конец запроса усечён. Перенесите вопрос в начало или увеличьте --query-limit.",
              file=sys.stderr,flush=True)
    return dict(query_tokens=n,query_limit=limit,truncated=n>limit)


class PageIndex:
    """Compute document norms and page membership once per loaded corpus."""
    def __init__(self,docs,matrix):
        self.docs = docs
        self.matrix = matrix
        self.norm = np.linalg.norm(matrix,axis=1)
        if len(self.norm)!=len(docs) or (self.norm==0).any() or not np.isfinite(self.norm).all():
            raise ValueError("invalid document matrix")
        pages = {}
        self.inverse = np.asarray([pages.setdefault(d["page"],len(pages)) for d in docs])
        self.count = len(pages)

    def hits(self,vector,top):
        """Stable tie order by page appearance, then by passage appearance."""
        if top < 1 or not self.count:
            raise ValueError("top and index size must be positive")
        scores = (self.matrix @ vector)/(self.norm*np.linalg.norm(vector))
        if not np.isfinite(scores).all():
            raise ValueError("invalid score")
        if self.count < len(scores):
            values = np.full(self.count,-np.inf,dtype=scores.dtype)
            np.maximum.at(values,self.inverse,scores)
            winners = np.flatnonzero(scores==values[self.inverse])
            best = np.full(self.count,len(scores))
            np.minimum.at(best,self.inverse[winners],winners)
        else:
            values,best = scores,None
        limit = min(top,len(values))
        threshold = np.partition(values,-limit)[-limit]
        ids = np.flatnonzero(values>=threshold)
        for j in ids[np.argsort(-values[ids],kind="stable")[:limit]]:
            d = self.docs[j if best is None else best[j]]
            yield dict(page=d["page"],id=d["id"],score=float(values[j]),text=d["text"])


def profile_maps(profile,root,seed=None):
    """Use a dev selection report without consulting any test outcomes."""
    plan = json.loads(profile.read_text(encoding="utf-8-sig"))
    if plan["format"]!="ce.sequence.v1":
        raise ValueError("unsupported C/E profile")
    seed = min(plan["seeds"]) if seed is None else seed
    maps,checks = {},{}
    for domain in ("pg","fiqa"):
        options = [(root/p,v) for p,v in plan["paths"].items()
                   if v["domain"]==domain and v["seed"]==seed and "address" in v["roles"]]
        if len(options)!=1:
            raise ValueError(f"expected one selected map for {domain} seed {seed}")
        path,entry = options[0]
        if sha(path)!=entry["sha256"]:
            raise ValueError(f"changed domain map: {path}")
        maps[domain] = path
        meta = plan["datasets"][domain]
        checks[domain] = meta["docs"],meta["index"]
    return maps,checks


class Search:
    def __init__(self, args):
        from transformers import AutoTokenizer
        from mosaic8.train.__main__ import load_model

        self.args = args
        self.maps = {"pg":args.map_pg, "fiqa":args.map_fiqa}
        self.checks = {}
        if args.profile:
            self.maps,self.checks = profile_maps(args.profile,args.artifacts,args.seed)
        self.loaded = {}
        self.model = load_model(args.model, args.device)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        self.select(args.domain, args.use_map or args.domain)

    def select(self, domain, name):
        import torch
        from mosaic8.train import apply_map, restore_model

        if domain not in self.maps or name not in ("pg","fiqa","base"):
            raise ValueError("Expected domain pg|fiqa and map pg|fiqa|base")
        path = self.maps.get(name)
        if name != "base" and not path:
            raise ValueError(f"Supply --map-{name} or use --use-map base")
        if self.args.rebuilt and path:
            folder = mapped_folder(self.args.cache, domain, path, getattr(self.args, "rebuilt_root", None))
            meta = json.loads((folder/"map.json").read_text(encoding="utf8"))
            if meta["map_sha256"] != sha(path) or meta["domain"] != domain:
                raise ValueError("incorrect rebuilt index")
        else:
            folder = self.args.cache/domain
        if folder not in self.loaded:
            source = self.args.data/domain/"docs.jsonl"
            docs = read(source)
            matrix,info = load_index(folder,docs)
            if self.checks:
                corpus_hash,fixed_hash = self.checks[domain]
                if sha(source)!=corpus_hash or (folder==self.args.cache/domain and info["sha256"]!=fixed_hash):
                    raise ValueError(f"wrong corpus or index for profile: {domain}")
            self.loaded[folder] = (PageIndex(docs,matrix),info["sha256"])
        map_hash = None
        if path:
            spec = torch.load(path, map_location="cpu", weights_only=True)
            if spec["domain"] != name:
                raise ValueError("wrong map domain")
            apply_map(self.model,spec)
            map_hash = sha(path)
        else:
            restore_model(self.model)
        self.domain, self.name, self.map_hash = domain, name, map_hash
        self.index,self.index_hash = self.loaded[folder]

    def query(self,text):
        from mosaic8.train.__main__ import encode

        status = token_status(self.tokenizer,text,self.args.query_limit)
        vector = encode(self.model,self.tokenizer,[dict(text=text)],length=self.args.query_limit)[0]
        found = list(self.index.hits(vector,self.args.top))
        if self.domain == "pg":
            for h in found:
                h["url"] = "https://www.postgresql.org/docs/17/"+h["page"]
        return dict(domain=self.domain,map=self.name,map_sha256=self.map_hash,
                    index_sha256=self.index_hash, query=text, hits=found,**status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain",default="pg",choices=["pg","fiqa"])
    parser.add_argument("--map-pg",type=Path)
    parser.add_argument("--map-fiqa",type=Path)
    parser.add_argument("--profile",type=Path,help="C/E plan JSON from mosaic8.train.plan")
    parser.add_argument("--artifacts",type=Path,default=Path("."),help="root for profile map paths")
    parser.add_argument("--seed",type=int,help="profile seed, default smallest seed for each domain")
    parser.add_argument("--use-map",choices=["pg","fiqa","base"])
    parser.add_argument("--model",default="../bge-m3")
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--cache",type=Path,default=Path("cache"))
    parser.add_argument("--rebuilt-root", type=Path, metavar="DIR",
                        help="read mapped indexes under DIR with --rebuilt (default: CACHE/reindex)")
    parser.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    parser.add_argument("--rebuilt",action="store_true",help="use reindex output for the selected map")
    parser.add_argument("--top",type=int,default=5)
    parser.add_argument("--query-limit",type=int,default=96,metavar="N",
                        help="Лимит с особыми токенами, по умолчанию 96. Для длинного текста "
                             "задайте --query-limit 256 или перенесите сам вопрос в начало.")
    parser.add_argument("--query",action="append",help="repeat for multiple queries or session commands")
    args = parser.parse_args()
    if args.profile and (args.map_pg or args.map_fiqa):
        parser.error("choose --profile or explicit --map-pg/--map-fiqa")
    if not args.profile and args.seed is not None:
        parser.error("--seed requires --profile")
    if not 3 <= args.query_limit <= 8192:
        parser.error("--query-limit должен быть в пределах 3–8192")
    session = Search(args)
    for line in args.query or sys.stdin:
        text = line.strip()
        if not text:
            continue
        if text == "/quit":
            break
        if text.startswith("/domain "):
            domain = text.split()[1]
            session.select(domain,domain)
        elif text.startswith("/map "):
            session.select(session.domain,text.split()[1])
        else:
            print(json.dumps(session.query(text),ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
