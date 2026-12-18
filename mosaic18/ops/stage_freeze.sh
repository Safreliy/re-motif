#!/bin/sh
# Use the announced file and digest without editing JSON or converting line endings.
set -eu
plan=$1
digest=$2
python3 -B mosaic18/ops/check_freeze.py "$plan" "$digest" >scratch/pairs.json
ssh gpu-5070-ti 'powershell -NoProfile -Command "if ([IO.DriveInfo]::new(\"C\").AvailableFreeSpace -lt 12200MB -or (Test-Path C:\MosaicXVIII\runs\freeze.json)) {exit 1}"'
scp "$plan" gpu-5070-ti:C:/MosaicXVIII/runs/freeze.json
actual=$(ssh gpu-5070-ti 'powershell -NoProfile -Command "(Get-FileHash C:\MosaicXVIII\runs\freeze.json).Hash.ToLower()"' | tr -d '\r')
[ "$actual" = "$digest" ] || exit 1
printf 'GPU freeze SHA256 %s\n' "$actual"
