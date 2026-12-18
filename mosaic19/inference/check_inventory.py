"""Compare registry sizes and an independently generated GPU-host budget to the reference."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as fh:
        return list(csv.DictReader(fh))


def check(root, reference):
    baseline = json.loads(reference.read_bytes())
    assert baseline["revision"]=="96ea0a8503cae69ab63ba4710bce595e50d2998e"
    source = json.loads((root/"ops_source.json").read_bytes())
    assert source["revision"]==baseline["revision"]
    assert source["keys"]==baseline["tensor_count"]==sum(r["keys"] for r in source["shards"])
    assert sum(source["payload_by_dtype"].values())==baseline["tensor_bytes"]
    expected = {"model/"+s["filename"]:s for s in baseline["shards"]}
    by_path = {}
    for row in source["shards"]:
        key = row["path"]
        shard = expected[key]
        assert key not in by_path and len(bytes.fromhex(row["sha256"]))==32
        assert row["header_sha256"]==shard["header_sha256"]
        assert row["header_bytes"]==8+shard["header_bytes"]
        assert row["keys"]==shard["tensor_count"]
        assert row["bytes"]-row["header_bytes"]==shard["tensor_bytes"]
        by_path[key] = (row["bytes"],row["sha256"])
    registry = {}
    for line in (root/"registry.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["kind"]=="verified_download" and row["path"].endswith(".safetensors"):
            key = row["path"]
            assert not row["alias"]
            registry[key] = (row["bytes"],row["sha256"])
            assert registry[key]==by_path[key]
    sizes = {"model/"+s["filename"]:s["file_bytes"] for s in baseline["shards"]}
    assert len(sizes)==33 and {k:v[0] for k,v in by_path.items()}==sizes
    assert sum(sizes.values())==baseline["shard_file_bytes"]
    assert sum(8+s["header_bytes"] for s in baseline["shards"])==sum(sizes.values())-baseline["tensor_bytes"]
    data = read_csv(Path(__file__).with_name("reference.csv"))
    host = root/"infer_budget.csv"
    if host.exists():
        assert data==read_csv(host)
    original = data[0]
    assert int(original["storage"])+int(original["excluded"])==baseline["tensor_bytes"]
    digest = hashlib.sha256(json.dumps(by_path,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(registry_shards=len(registry),matching_headers=len(by_path),source_mapping_sha256=digest,
                file_bytes=sum(sizes.values()),tensor_bytes=baseline["tensor_bytes"],
                text_bytes=int(original["storage"]),budget_rows_equal=len(data) if host.exists() else None)


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
