"""Dependency-free reader for the specific XIII ByteLevel BPE vocabulary."""
import json
import re
import unicodedata
from functools import lru_cache


def byte_map():
    visible = list(range(33,127))+list(range(161,173))+list(range(174,256))
    table = {i:chr(i) for i in visible}
    for i in range(256):
        if i not in table:
            table[i]=chr(256+len(table)-len(visible))
    return table


@lru_cache(maxsize=None)
def family(c):
    if c in "'strevmdl ":
        return c
    if c.isspace():
        return "\n"
    return {"L":"L","N":"N"}.get(unicodedata.category(c)[0],"!")


# Match the ByteLevel regex on a character-class projection preserving offsets.
PARTS=re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[Lstrevmdl]+| ?N+| ?[!']+|\s+(?!\S)|\s+")


class LocalBPE:
    def __init__(self,path):
        cfg=json.loads(path.read_text(encoding="utf8"))
        pre=cfg["pre_tokenizer"]
        m=cfg["model"]
        if (pre["type"]!="ByteLevel" or pre["add_prefix_space"] or not pre.get("use_regex",True)
                or m["type"]!="BPE" or m.get("dropout") or m.get("continuing_subword_prefix")
                or m.get("end_of_word_suffix") or m.get("ignore_merges")):
            raise ValueError("unsupported tokenizer settings")
        self.chars=byte_map()
        self.reverse={v:k for k,v in self.chars.items()}
        self.vocab=m["vocab"]
        self.raw={v:bytes(self.reverse[c] for c in k) for k,v in self.vocab.items()}
        self.rank={tuple(p.split(" ") if isinstance(p,str) else p):i for i,p in enumerate(m["merges"])}

    @lru_cache(maxsize=65536)
    def piece(self,s):
        atoms=[self.chars[b] for b in s.encode()]
        while len(atoms)>1:
            candidates=((self.rank[p],i) for i,p in enumerate(zip(atoms,atoms[1:])) if p in self.rank)
            _,i=min(candidates,default=(None,None))
            if i is None:
                break
            atoms[i:i+2]=[atoms[i]+atoms[i+1]]
        return tuple(self.vocab[a] for a in atoms)

    def encode(self,s):
        if "<|doc|>" in s:
            raise ValueError("literal special token")
        projected="".join(map(family,s))
        return [v for match in PARTS.finditer(projected)
                for v in self.piece(s[match.start():match.end()])]

    def decode(self,ids):
        return b"".join(map(self.raw.__getitem__,ids)).decode()
