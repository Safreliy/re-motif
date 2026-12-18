#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p scratch mosaic17/runs
ssh -o ConnectTimeout=15 -o ServerAliveInterval=15 gpu-5070-ti 'cd /d C:\MosaicXVII && tar -cf - --exclude=*.pt --exclude=*.pth --exclude=*.bin --exclude=*.tmp --exclude=*.safetensors runs worker.log logs' >scratch/logs.tar
tar xf scratch/logs.tar -C mosaic17 runs
tar xf scratch/logs.tar -C scratch logs
for f in scratch/logs/*.log; do
    id=$(basename "$f" .log)
    case "$id" in
        p_c_*|*joint*|*combo*) grep -F "\"tying\"" "$f" > "mosaic17/runs/$id/tying.jsonl" || true ;;
        dispatch|preflight|sealed|extra*|repeat*|evalsmoke*|bsmoke*|bench*|n1|n2|n3) cp "$f" "mosaic17/runs/$id.log" ;;
    esac
done
tar xOf scratch/logs.tar worker.log > mosaic17/runs/worker.jsonl
tail -2 mosaic17/runs/worker.jsonl
