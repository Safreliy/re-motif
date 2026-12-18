"""python -m mosaic18.summarize18 mosaic18/runs --out scratch/timing"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def parse(path):
    for line in path.read_text(encoding='utf-8-sig', errors='replace').splitlines():
        if line.startswith('{'):
            yield json.loads(line)


def real(run):
    args, result = read(run/'args.json'), read(run/'result.json')
    assert (args['seed'],args['steps'],args['seconds'],args['lr']) == (180702,8192,420,.0005)
    assert args['stop_at'] == result['step'] == 96
    assert result['deterministic'] == result['graph'] == run.name.endswith('g')
    assert result['tokens'] == 96*8192
    rows = {r['step']:r['seconds'] for r in parse(run/'metrics.jsonl')}
    prep = result['prepare_s']
    sec = (rows[96]-rows[8])/88
    blocks = [(rows[i]-rows[i-8])/8 for i in range(16,97,8)]
    assert sec > 0 and prep > 0 and abs(rows[96]-result['seconds']) < 1e-5

    def forecast(overhead):
        # Preserve first 8 steps. Model a continuous number of steps, not a measured run.
        return (8 + (420-overhead-rows[8])/sec)*8192

    return dict(run=run.name,variant=args['variant'],graph=args['graph'],prepare_s=prep,
                first8_s=rows[8],total96_s=rows[96],steady_ms=sec*1000,
                min8_ms=min(blocks)*1000,max8_ms=max(blocks)*1000,tok_s=8192/sec,
                projected_tokens=forecast(0),with_prep_tokens=forecast(prep))


def collect(path):
    checks, timings = [], []
    groups = defaultdict(list)
    variant = None
    for r in parse(path):
        if 'variant' in r:
            variant = r['variant']
        if 'rows' in r:
            first, last = r['rows'][0],r['rows'][-1]
            checks.append(dict(run=path.stem,variant=variant,
                               test=r.get('control',r.get('check')),passed=r['passed'],
                               output=first['output'],grad=first['grad'],update=first['update'],
                               drift=last['drift'],max_loss=max(x['loss'] for x in r['rows'])))
        if 'median_ms' in r:
            groups[variant,r.get("path",""),r['mode'],r['batch'],r['graph'],r['views']].append(r)
    for (variant,implementation,mode,b,graph,views), pair in groups.items():
        if len(pair) != 2:
            continue
        assert [r['block'] for r in pair] in ([0,3],[1,2])
        ms = [v for r in pair for v in r['ms']]
        center = median(ms)
        tokens = b if mode=='decode' else b*512
        timings.append(dict(run=path.stem,variant=variant,path=implementation,mode=mode,batch=b,graph=graph,
                            views=views,diagnostic=pair[0].get('diagnostic_only',False),
                            median_ms=center,mad_ms=median(abs(v-center) for v in ms),
                            tok_s=tokens*1000/center,peak_bytes=max(r['peak_bytes'] for r in pair),
                            prepare_s=median(r['prepare_s'] for r in pair),
                            kv_s=median(r.get('kv_s',0) for r in pair)))
    return checks,timings


def paired(path):
    """Only complete ABBA groups with intact before/after checkpoint identities."""
    rows = list(parse(path))
    if not rows or not rows[-1].get("unchanged"):
        return []
    before = rows[0]["before"]
    assert before == rows[-1]["after"]
    dense,bank = before
    seed = dense["seed"]
    assert seed == bank["seed"] and dense["variant"] == "narrow"
    groups = defaultdict(list)
    for row in rows:
        if "ms" in row:
            groups[row["mode"],row["batch"],row["path"]].append(row)
    results = []
    for (mode,batch,impl), blocks in sorted(groups.items()):
        assert [r["block"] for r in blocks] == [0,1,2,3]
        for row,meta in zip(blocks,[dense,bank,bank,dense]):
            assert all(row[k]==v for k,v in meta.items())
            assert row["median_ms"] == median(row["ms"])
        result = dict(run=path.stem,seed=seed,primary=seed==180711,mode=mode,batch=batch,path=impl)
        for prefix,indices in (("dense",(0,3)),("bank",(1,2))):
            samples = [v for i in indices for v in blocks[i]["ms"]]
            result[prefix+"_ms"] = median(samples)
            a,b = (blocks[i]["median_ms"] for i in indices)
            result[prefix+"_block1_ms"] = a
            result[prefix+"_block2_ms"] = b
            result[prefix+"_block_gap_pct"] = 200*abs(a-b)/(a+b)
        result["latency_pct"] = 100*(result["bank_ms"]/result["dense_ms"]-1)
        result["throughput_pct"] = 100*(result["dense_ms"]/result["bank_ms"]-1)
        results.append(result)
    return results


def spread(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["mode"],r["batch"],r["path"]].append(r)
    for (mode,batch,impl), items in sorted(groups.items()):
        seeds = sorted(r['seed'] for r in items)
        assert len(seeds)==len(set(seeds))
        if seeds != [180711,180712,180713]:
            continue
        summary = dict(mode=mode,batch=batch,path=impl,n=len(items))
        for metric in ("dense_ms","bank_ms","latency_pct","throughput_pct"):
            values = [r[metric] for r in items]
            summary[metric+"_median"] = median(values)
            summary[metric+"_min"] = min(values)
            summary[metric+"_max"] = max(values)
        yield summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    tables = dict(checks=[],abba=[],projection=[],pairs=[])
    for f in sorted((args.runs/'stdout').glob('d*.txt')):
        if f.stem.startswith(('dd','dg','dv','db')):
            if f.stem.startswith("db"):
                pairs = paired(f)
                if not pairs:
                    continue
                tables["pairs"].extend(pairs)
            checks, timings = collect(f)
            tables['checks'].extend(checks)
            tables['abba'].extend(timings)
    for f in sorted(args.runs.glob('dr_??/result.json')):
        tables['projection'].append(real(f.parent))
    tables["spread"] = list(spread(tables["pairs"]))
    for name, rows in tables.items():
        if rows:
            with (args.out/('cuda_'+name+'.csv')).open('w',encoding='utf8',newline='') as file:
                writer = csv.DictWriter(file,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == '__main__':
    main()
