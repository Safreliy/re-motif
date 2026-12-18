#!/bin/sh
# Replace the pending queue atomically. Completed/started IDs remain protected by logs.
set -eu
mkdir -p scratch
python3 - "$@" <<'PY' > scratch/queue.next
import json, re, sys
tasks = []
for file in sys.argv[1:]:
    with open(file, encoding="utf-8-sig") as f:
        tasks.extend(json.load(f))
assert tasks and len(set(t['id'] for t in tasks)) == len(tasks)
for t in tasks:
    assert re.fullmatch('[a-zA-Z0-9_-]+', t['id'])
    assert isinstance(t['args'], list) and all(isinstance(a,str) for a in t['args'])
    assert t['gib'] > 0 and ('--save' not in t['args'] or t['gib'] >= .28)
print(json.dumps(tasks))
PY
ssh gpu-5070-ti 'powershell -NoProfile -Command "if ([IO.DriveInfo]::new(\"C\").AvailableFreeSpace -lt 10496MB) {exit 1}"'
scp scratch/queue.next gpu-5070-ti:C:/MosaicXVIII/
ssh gpu-5070-ti 'cd /d C:\MosaicXVIII && move /y queue.next queue.json && powershell -NoProfile -Command "gc worker.log -Tail 2; (gc queue.json -Raw | ConvertFrom-Json).id"'
