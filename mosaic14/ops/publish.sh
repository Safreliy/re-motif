#!/bin/sh
set -eu
cd "$(dirname "$0")"
archive=$(mktemp)
trap 'unlink "$archive"' EXIT
(cd plans && python3 -m zipfile -c "$archive" jobs.json cfg)
scp "$archive" gpu-5070-ti:D:/MosaicXIV/plan.zip
command14=$(cat <<'PS' | iconv -t UTF-16LE | base64 -w0
. D:\MosaicXIV\ops\env.ps1
& $py ops/install_plan.py
exit $LASTEXITCODE
PS
)
ssh gpu-5070-ti "powershell -NoProfile -NonInteractive -EncodedCommand $command14"
