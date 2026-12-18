#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python3 -B mosaic17/ops/closeout.py "$@" > scratch/final.next
scp scratch/final.next gpu-5070-ti:C:/MosaicXVII/
ssh gpu-5070-ti 'cd /d C:\MosaicXVII && move /y final.next queue.json'
