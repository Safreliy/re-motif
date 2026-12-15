"""Validate actual command-line round trips against both pre-test profiles."""
import argparse
from pathlib import Path
import json
from .bank import read
from .paired import rows, digest
from .registration import REFERENCES


def verify(folder, plan):
    anchors = read(REFERENCES)
    profiles = read(plan)
    output = {}
    for job, suffix in [('72x','practical'),('72y','address')]:
        log = folder / 'jobs' / (job + '.log')
        pg, fiqa, returned = list(rows(log))
        if pg != returned or pg['domain'] != 'pg' or fiqa['domain'] != 'fiqa':
            raise ValueError('CLI did not restore the first result')
        result = dict(log_sha256=digest(log), return_equal=True)
        for record in (pg, fiqa):
            domain = record['domain']
            expected = profiles['domains'][domain][suffix]
            if record['map_sha256'] != expected['sha256'] or record['map'] != domain:
                raise ValueError('wrong CLI profile')
            if record['index_sha256'] != anchors['indexes'][f'cache/{domain}/docs.npy']:
                raise ValueError('CLI used another index')
            result[domain] = dict(query=record['query'], path=expected['path'],
                                  sha256=record['map_sha256'], index=record['index_sha256'],
                                  hits=[(h['page'], h['score']) for h in record['hits'][:3]])
        output[suffix] = result
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('plan', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory,args.plan), ensure_ascii=False, indent=2))
