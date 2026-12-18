#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p scratch mosaic18/runs
exec 8>scratch/mirror.lock
flock -w 120 8
ssh -o ConnectTimeout=15 -o ServerAliveInterval=15 gpu-5070-ti 'cd /d C:\MosaicXVIII && tar -cf - --exclude=*.pt --exclude=*.pth --exclude=*.bin --exclude=*.tmp --exclude=*.safetensors runs worker.log logs' >scratch/logs.tar
tar xf scratch/logs.tar -C mosaic18 runs
tar xf scratch/logs.tar -C scratch logs
tar xOf scratch/logs.tar worker.log > mosaic18/runs/worker.jsonl
python3 mosaic18/ops/collect.py
tail -2 mosaic18/runs/worker.jsonl
