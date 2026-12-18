"""Download only public Spider train. SQL is inert data. Never execute input strings."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess

SHA = 'cb4b681558f6f8f428e516fb94c5a1cb19c5a0a0c153c0618c8cc4a28115d4cb'
URL = 'https://huggingface.co/datasets/xlangai/spider/resolve/main/spider/train-00000-of-00001.parquet'
SPLITS = ('train','calibration','dev','test')
COLUMNS = ['db_id','question','query']
AGG = re.compile(r'^\s*select\s+(min|max|avg|sum)\s*\(', re.I)


def sha(x):
    return hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()


def read(path):
    if importlib.util.find_spec('pyarrow'):
        import pyarrow.parquet as pq
        return pq.read_table(path,columns=COLUMNS).to_pylist()
    if importlib.util.find_spec('polars'):
        import polars as pl
        return pl.read_parquet(path,columns=COLUMNS).to_dicts()
    import duckdb
    # Only column selection, no execution of dataset SQL.
    return [dict(zip(COLUMNS,row)) for row in
            duckdb.read_parquet(str(path)).project('db_id,question,query').fetchall()]


def split(rows):
    # Remove normalized duplicate questions, including paraphrases identical after casing.
    by_db = {}
    seen = set()
    for i,r in enumerate(rows):
        key = ' '.join(r['question'].casefold().split())
        if key in seen:
            continue
        seen.add(key)
        by_db.setdefault(r['db_id'],[]).append((i,r))
    # Stratify by number of distinct aggregate queries. Keep entire DB in one split.
    def key(db):
        unique = {r['query'].casefold() for _,r in by_db[db] if AGG.match(r['query'])}
        return (-len(unique),sha('1901/'+db))
    result = {k:[] for k in SPLITS}
    for i,db in enumerate(sorted(by_db,key=key)):
        n = (2,3,0,1,2,3,0,0)[i%8]
        part = SPLITS[n]
        for idx,r in by_db[db]:
            record = dict(r,domain='sql',split=part,id=100000*(n+1)+70000+idx)
            result[part].append(record)
    return result


def api(root):
    url = 'https://datasets-server.huggingface.co/rows?dataset=xlangai%2Fspider&config=spider&split=train&length=100&offset='
    rows, hashes = [], []
    for offset in range(0,7000,100):
        cache = root/f'rows_{offset:04}.json'
        if cache.exists():
            buf = cache.read_bytes()
        else:
            buf = subprocess.check_output(['curl.exe','-fsSL','--proto','=https','--proto-redir','=https',
                                           '--max-time','30','--retry','2',url+str(offset)])
        page = json.loads(buf)
        if page['num_rows_total']!=7000 or len(page['rows'])!=100:
            raise ValueError(offset)
        for record in page['rows']:
            if record['row_idx']!=len(rows) or set(record.get('truncated_cells',[])) & set(COLUMNS):
                raise ValueError('inconsistent page')
            rows.append({k:record['row'][k] for k in COLUMNS})
        if not cache.exists():
            tmp = cache.with_suffix('.tmp')
            tmp.write_bytes(buf)
            tmp.replace(cache)
        hashes.append(sha(buf))
        if offset%1000==0:
            print('offset',offset,flush=True)
    return rows,dict(source=url,page_sha256=hashes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--api',action='store_true')
    root = Path('data/spider')
    root.mkdir(parents=True,exist_ok=True)
    if parser.parse_args().api:
        rows,report = api(root)
    else:
        path = root/'train.parquet'
        if not path.exists():
            buf = subprocess.check_output(['curl.exe','-fsSL','--proto','=https','--proto-redir','=https',
                                           '--max-time','90','--retry','2',URL])
            if sha(buf)!=SHA:
                raise ValueError('unexpected download')
            path.write_bytes(buf)
        if sha(path.read_bytes())!=SHA:
            raise ValueError('wrong source file')
        rows = read(path)
        report = dict(source=URL,sha256=SHA)
    report.update(seed=1901,total=len(rows),files={})
    for part,records in split(rows).items():
        data = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records).encode()
        dest = root/(part+'.jsonl')
        if dest.exists() and dest.read_bytes()!=data:
            raise ValueError('split already present and differs')
        dest.write_bytes(data)
        dbs = sorted({r['db_id'] for r in records})
        usable = {r['db_id'] for r in records if AGG.match(r['query'])}
        report['files'][part] = dict(sha256=sha(data),dbs=dbs,n=len(records),aggregate_dbs=len(usable))
        print(part,len(records),len(dbs),len(usable))
    Path('summaries/spider.json').write_text(json.dumps(report,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
