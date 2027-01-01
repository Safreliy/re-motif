"""Read only the open S2 Brown fit documents for the S18 CPU preflight."""
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile

CORPUS = Path("data/brown").resolve()
BROWN_SHA = "9b275f9b3b95d7bd66ccfb7cd259f445a13bbe5d1f4107aba09fd3e8364bafa6"
MEMBER = re.compile(r"brown/c[a-z][0-9]{2}")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def document_key(name):
    return sha(("S2-ASUS-260126|" + name).encode("ascii"))


def fit_documents():
    archive_path = CORPUS / "brown.zip"
    if sha(archive_path.read_bytes()) != BROWN_SHA:
        raise ValueError("Brown archive digest mismatch")
    expected_ids = (CORPUS / "fit.ids").read_text(encoding="ascii").splitlines()
    available = []
    with ZipFile(archive_path) as archive:
        names = sorted((name for name in archive.namelist() if MEMBER.fullmatch(name)), key=document_key)
        if len(names) != 500 or len(set(names)) != 500:
            raise ValueError("Brown archive inventory mismatch")
        fit = names[:100]
        if [document_key(name) for name in fit] != expected_ids:
            raise ValueError("Open Brown fit roster mismatch")
        for name in fit:
            text = " ".join(word.rsplit("/", 1)[0] for word in archive.read(name).decode("latin-1").split())
            historic = text.find(" ", len(text) // 3)
            start = text.find(" ", historic + 3001)
            if min(historic, start) < 0:
                raise ValueError("Open fit has a missing tail boundary")
            tail = text[start + 1:].encode("utf-8")
            if len(tail) < 1024:
                raise ValueError("Open fit has a short tail")
            available.append((document_key(name), tail))
    manifest = hashlib.sha256()
    for key, tail in available:
        manifest.update(key.encode("ascii"))
        manifest.update(len(tail).to_bytes(8, "little"))
        manifest.update(tail)
    return available, {
        "split": "fit",
        "eligible": len(available),
        "archive_sha256": BROWN_SHA,
        "panel_sha256": manifest.hexdigest(),
        "policy": "S16-format open Brown fit tails, no other splits",
    }
