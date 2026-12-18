#!/bin/sh
# Run from the repository root, one instance per operator session.
while [ "$(date -u +%s)" -lt "$(date -ud '2026-12-18 03:07:00' +%s)" ]; do
    sh mosaic17/ops/mirror.sh >>scratch/mirror.log 2>&1 || echo "Mirror error at $(date -u)" >&2
    sleep 315
done
