"""Cross-check mirrored verified-download entries with archive offsets, not file contents."""
from pathlib import Path
import gzip
import json
import re
import sys


def check(registry,reference):
    inv = json.loads((reference/"qwen4-inventory.json").read_bytes())
    assert inv["revision"]=="96ea0a8503cae69ab63ba4710bce595e50d2998e"
    with gzip.open(reference/"qwen4-tensor-headers.json.gz") as f:
        metadata = json.load(f)
    with gzip.open(reference/"qwen4-index.json.gz") as f:
        index = json.load(f)["weight_map"]
    entries = {}
    source = registry.suffix==".json"
    if source:
        manifest = json.loads(registry.read_bytes())
        assert manifest["revision"]==inv["revision"] and manifest["keys"]==len(index)
        records = manifest["shards"]
        assert len(records)==33
    else:
        records = [json.loads(line) for line in registry.read_text("utf-8-sig").splitlines()]
    for rec in records:
        if (source or rec["kind"]=="verified_download") and rec["path"].startswith("model/model-"):
            name = rec["path"].split("/")[-1]
            if name not in metadata:
                continue
            assert re.fullmatch("[0-9a-f]{64}",rec["sha256"])
            if name in entries:
                assert entries[name]["sha256"]==rec["sha256"]
            entries[name] = rec
    missing = []
    headers = payload = count = 0
    for part in inv["shards"]:
        name = part["filename"]
        tensors = metadata[name]
        offset = 0
        for key,val in sorted(tensors.items(),key=lambda p:p[1]["data_offsets"][0]):
            assert index[key]==name and val["data_offsets"][0]==offset
            offset = val["data_offsets"][1]
        assert offset==part["tensor_bytes"] and len(tensors)==part["tensor_count"]
        size = part["header_bytes"]+8
        assert part["file_bytes"]==offset+size
        headers += size
        payload += offset
        count += len(tensors)
        if name in entries:
            assert entries[name]["bytes"]==offset+size
            if source:
                assert entries[name]["header_bytes"]==size
                assert entries[name]["header_sha256"]==part["header_sha256"]
                assert entries[name]["keys"]==len(tensors)
        else:
            missing.append(name)
    assert count==len(index)==inv["tensor_count"] and payload==inv["tensor_bytes"]
    assert payload+headers==inv["shard_file_bytes"]
    assert len(metadata)==len(inv["shards"])==33
    if source:
        assert sum(manifest["payload_by_dtype"].values())==payload
    return dict(tensors=count,payload=payload,headers_with_length=headers,
                total=payload+headers,registry_matches=len(entries),missing=missing)


if __name__=="__main__":
    result = check(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(result,indent=2))
    sys.exit(bool(result["missing"]))
