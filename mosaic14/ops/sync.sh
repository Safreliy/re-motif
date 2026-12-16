#!/bin/sh
# Only public raw metrics and logs. Do not transfer the source corpus or weights.
set -eu
cd "$(dirname "$0")"/..
tmp=$(mktemp -d)
trap 'for f in "$tmp/snap.zip" "$tmp/usage.json"; do if [ -f "$f" ]; then unlink "$f"; fi; done; rmdir "$tmp"' EXIT
command14=$(cat <<'PS' | iconv -t UTF-16LE | base64 -w0
. D:\MosaicXIV\ops\env.ps1
& $py ops/snapshot.py
exit $LASTEXITCODE
PS
)
ssh gpu-5070-ti "powershell -NoProfile -NonInteractive -EncodedCommand $command14"
scp gpu-5070-ti:D:/MosaicXIV/snap.zip "$tmp/"
python3 -m zipfile -e "$tmp/snap.zip" .
python3 ops/usage.py >"$tmp/usage.json"
mv "$tmp/usage.json" raw/usage.json
tail -4 raw/events.jsonl
