"""Optional separate public prose stratum. Never changes pilot documents."""
import re
import subprocess
from pathlib import Path
from .prepare import sha, write

# Distinct titles. Interleaved assignment per prepare.write.
BOOKS = (1342, 2701, 11, 84, 1661, 98, 1400, 120, 345, 174, 1952, 76,
         1080, 1232, 74, 1260, 2600, 158, 35, 2542, 43, 219, 16328, 244,
         768, 236, 514, 28054, 55, 203, 160, 3207)


def prepare(root):
    rows = []
    cache = root/'books'
    cache.mkdir(parents=True, exist_ok=True)
    for i, book in enumerate(BOOKS):
        url = f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt'
        file = cache/f'{book}.txt'
        if not file.exists():
            raw = subprocess.check_output(['curl.exe','-fsS','--max-time','25',url])
        else:
            raw = file.read_bytes()
        body = re.split(r'\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK .*?\*\*\*',
                        raw.decode('utf-8-sig'), maxsplit=1, flags=re.I)[1]
        body = body.split('*** END OF')[0].replace('\r','')
        text = body[len(body)//3:].partition('\n')[2].strip()[:49000]
        if len(text)<4096:
            raise ValueError(book)
        if not file.exists():
            file.write_bytes(raw)
        rows.append(dict(source=url, source_sha256=sha(raw), domain='prose',
                         text=text, sha256=sha(text.encode())))
    if len({r['sha256'] for r in rows}) != len(BOOKS):
        raise ValueError('duplicate')
    write([rows], root, 'prose')


if __name__ == '__main__':
    prepare(Path('prose'))
