#!/bin/sh
# All referenced Python modules must already be staged under C:\MosaicXVII.
set -eu
cd "$(dirname "$0")/../.."
mkdir -p scratch
python3 mosaic17/ops/plan.py > scratch/queue.next
scp scratch/queue.next gpu-5070-ti:C:/MosaicXVII/
ssh gpu-5070-ti 'cd /d C:\MosaicXVII && move /y queue.next queue.json'
