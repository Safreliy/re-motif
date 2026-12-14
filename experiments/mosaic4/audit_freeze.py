"""Recreate the pre-test audit from the committed raw tree and compare all outputs."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse

from audit import manifest, require, ROOT
from audit_prefix import evaluate
from stats import records, cost_table, summarize
from validation_lock import lock


def packed_logs(raw, folder):
    for name in ('b01','c01','d01','f01','g01','h01','b02','c02','d02','e02','f02','g02','h02'):
        with (folder/(name+'.jsonl')).open('wb') as file:
            for entry in sorted((raw/name).glob('[0-9]*.json')):
                file.write(entry.read_bytes().rstrip(b'\n\r')+b'\n')


def audit_files(raw, code, report):
    entries = (ROOT/'freeze.sha256').read_text().splitlines()
    require(len(entries)==31, 'Truncated ledger')
    for line in entries:
        h,name = line.split()
        source = raw if name.endswith('.pt') else ROOT if name=='manifest.json' else code
        data = (source/name).read_bytes()
        if source!=raw:
            data = data.replace(b'\r\n',b'\n')
        require(sha256(data).hexdigest()==h, f"Frozen bytes changed: {name}")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        packed_logs(raw,folder)
        rank,source = lock(folder)
        require(rank==json.loads((ROOT/'validation_rank.json').read_text()), 'Rank')
        require(source==json.loads((ROOT/'validation_source.json').read_text()), 'Source')
        plan = manifest(ROOT/'manifest.json')
        reference = json.loads((ROOT/'validation_cost.json').read_text())
        for tag in ('f02','g02','h02'):
            prices = report/tag/'cost.csv'
            counts = summarize(records([folder/(tag+'.jsonl')]),plan,'validation',costs=cost_table(prices))
            counts['price_sha256'] = sha256(prices.read_bytes()).hexdigest()
            require(counts==reference[tag], f'Price/replay mismatch: {tag}')
        for paired,filename in [(False,'audit_prefix.json'),(True,'audit_selection.json')]:
            actual = evaluate(records([folder/'b02.jsonl']),records([raw/'p01'/'prefix.json']),paired)
            require(actual==json.loads((ROOT/filename).read_text()),filename)
    print("OK: 31 hashes, six source fits × ten models, seven slots, three price tables, 120 × 32 validation maps")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=ROOT/"raw")
    parser.add_argument("--code",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--report",type=Path,default=ROOT/"report-validation")
    options = parser.parse_args()
    audit_files(options.raw,options.code,options.report)
