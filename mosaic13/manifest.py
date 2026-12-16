"""Create or check the SHA-256 inventory from the study directory."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess

ROOT = Path(__file__).resolve().parent
MANIFEST = "MANIFEST.sha256"


def local_path(root, name):
    rel = PurePosixPath(name)
    if not rel.parts or rel.is_absolute() or ".." in rel.parts or rel.as_posix() != name:
        raise ValueError(name)
    if re.search(r"[\\:\n\r\x00]", name) or name == MANIFEST:
        raise ValueError(name)
    path = root
    for part in rel.parts:
        path = path / part
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError(f"link or reparse point: {name}")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"not a regular file: {name}")
    return path


def digest(root, name):
    with local_path(root, name).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse(path):
    hashes = {}
    for line in path.read_text(encoding="utf8").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        if not match:
            raise ValueError(f"Malformed SHA-256 line in {path}")
        sha, name = match.groups()
        if name in hashes:
            raise ValueError(f"Duplicate entry: {name}")
        hashes[name] = sha.lower()
    if not hashes:
        raise ValueError(f"Empty manifest: {path}")
    return hashes


def inventory(root, sources):
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "."], cwd=root)
    names = tracked.decode().split("\0")
    hashes = {n: digest(root, n) for n in names if n and n != MANIFEST}
    for source in sources:
        for name, sha in parse(source).items():
            if name in hashes and hashes[name] != sha:
                raise ValueError(f"Different source versions: {name}")
            hashes[name] = sha
    return hashes


def check(root, hashes):
    failed = []
    for name, ref in hashes.items():
        try:
            if digest(root, name) != ref:
                failed.append(name)
        except (FileNotFoundError, NotADirectoryError):
            failed.append(name)
    if failed:
        raise SystemExit("Missing or changed: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--include", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    target = ROOT / MANIFEST
    if args.write:
        hashes = inventory(ROOT, args.include)
        target.write_text("".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)),
                          encoding="utf8", newline="\n")
        print(len(hashes), "entries written")
    else:
        hashes = parse(target)
        check(ROOT, hashes)
        print(len(hashes), "hashes verified")


if __name__ == "__main__":
    main()
