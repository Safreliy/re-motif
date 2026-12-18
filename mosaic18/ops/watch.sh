#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
mkdir -p scratch
exec 9>scratch/watch.lock
flock -n 9 || exit 0
while [ "$(date -u +%s)" -lt 1797595320 ] && [ ! -e scratch/stopwatch ]; do
    now=$(date +%s)
    last=$(stat -c %Y mosaic18/runs/worker.jsonl 2>/dev/null || echo 0)
    if [ "$((now-last))" -ge 300 ]; then
        timeout 95 sh mosaic18/ops/mirror.sh && orch-swarm share mosaic18/runs || echo "retry mirror" >&2
    fi
    sleep 20
done
