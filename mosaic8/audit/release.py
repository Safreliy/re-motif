"""Check an integrated checkout offline after restore and restore --all."""
import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shlex
import sys
from unittest.mock import patch

from .paired import digest, rows
from .reproduce import PUBLISHED


class Report(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []
        self.code = []
        self.in_code = False

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if 'id' in props:
            if props['id'] in self.ids:
                raise ValueError('duplicate HTML id')
            self.ids.add(props['id'])
        if tag == 'a':
            self.links.append(props['href'])
        if tag == 'code':
            self.in_code = True

    def handle_endtag(self, tag):
        if tag == 'code':
            self.in_code = False

    def handle_data(self, text):
        if self.in_code:
            self.code.append(text)


def verify(root, full):
    from mosaic8.search import __main__ as cli
    doc = Report()
    html = root/'REPORT-MOSAIC-8-BGE-M3.html'
    doc.feed(html.read_text(encoding='utf8'))
    doc.close()
    sources = {r['source']: r['license'] for r in rows(root/'mosaic8/data/dba_test.jsonl')}
    links = []
    for url in doc.links:
        if url.startswith('#'):
            if url[1:] not in doc.ids:
                raise ValueError('bad anchor '+url)
        else:
            links.append(url)
    if len(links)!=8:
        raise ValueError('missing attributions')
    for url,license_url in zip(links[::2],links[1::2]):
        if license_url != 'https://creativecommons.org/licenses/by-sa/'+sources[url].split()[-1]+'/':
            raise ValueError('license mismatch')
    paths = sorted(set(t for t in doc.code if re.fullmatch('mosaic8/[^ ]+',t)))
    for name in paths:
        if not (root/name).exists():
            raise ValueError('unavailable reference '+name)
    manifest = root/'mosaic8/results/frozen.json'
    if digest(manifest) != PUBLISHED:
        raise ValueError('unexpected release')
    files = json.loads(manifest.read_text(encoding='utf8'))['files']
    maps = {}
    for folder,n in [(root,4),(full,96)]:
        names = sorted((folder/'ce').rglob('*.pt'))
        if len(names)!=n:
            raise ValueError('restore inventory')
        for name in names:
            if digest(name)!=files[name.relative_to(folder).as_posix()]:
                raise ValueError('changed map '+str(name))
        maps[str(n)] = sum(p.stat().st_size for p in names)
    commands = re.findall(r'& \$py -X utf8 -m mosaic8.search ([^\n]+)', '\n'.join(doc.code))
    if len(commands)!=2:
        raise ValueError('missing CLI examples')
    profiles = []
    for command in commands:
        # Run the actual argument parser, stopping at the model-loading boundary.
        with patch.object(sys,'argv',['search',*shlex.split(command)]), patch.object(cli,'Search') as search, patch.object(sys,'stdin',[]):
            cli.main()
            args = search.call_args.args[0]
        if args.profile:
            selected,_ = cli.profile_maps(root/args.profile,root,args.seed)
            names = [v.relative_to(root).as_posix() for v in selected.values()]
        else:
            names = [args.map_pg.as_posix(), args.map_fiqa.as_posix()]
        profiles.append(names)
    if {name for names in profiles for name in names} != {p.relative_to(root).as_posix() for p in (root/'ce').rglob('*.pt')}:
        raise ValueError('profile mismatch')
    return dict(report_sha256=digest(html), frozen=PUBLISHED, internal=len(doc.links)-len(links),
                sources_and_licenses=links, paths=paths, restored_bytes=maps, parsed_profiles=profiles)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, default=Path('scratch/full'))
    args = parser.parse_args()
    print(json.dumps(verify(Path.cwd(),args.full.resolve()),indent=2))
