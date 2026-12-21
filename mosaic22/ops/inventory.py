"""Read-only inventory of known open XXI artifacts on the GPU host."""
import argparse
import base64
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile
import zlib

ARCHIVE = Path("context/files/mosaic21-6123731f.zip")
ARCHIVE_SHA = "69061b45033f38bbef1b77664604a02dd4ef93dfb0197a063101f9509345a54e"
MODEL_CODE = (
    "D:/MosaicXI/env/Lib/site-packages/transformers/models/qwen4_moe/"
    "modeling_qwen4_moe.py"
)
VERIFY = r'''
$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
$items=@(
foreach($obj in $Rows){
  $p=$obj.path
  if(-not (Test-Path -LiteralPath $p -PathType Leaf)){
    [pscustomobject]@{path=$p;state='missing'}
    continue
  }
  $item=Get-Item -LiteralPath $p
  if($item.Attributes -band [IO.FileAttributes]::ReparsePoint){
    [pscustomobject]@{path=$p;state='reparse'}
    continue
  }
  $hash=(Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash.ToLowerInvariant()
  $state='mismatch'
  if($hash -eq $obj.sha256 -and ($null -eq $obj.bytes -or $item.Length -eq $obj.bytes)){
    $state='match'
  }
  [pscustomobject]@{path=$p;bytes=$item.Length;sha256=$hash;state=$state}
})
$version = & 'D:\MosaicXI\env\Scripts\python.exe' -IB -S -c 'import sys; print(sys.version.split()[0])'
$transformers=Get-ChildItem -LiteralPath 'D:\MosaicXI\env\Lib\site-packages' -Filter 'transformers-*.dist-info' | Select-Object -ExpandProperty Name
$torchRoot='C:\Users\Administrator\remotif-time-bec9ea79\.venv\Lib\site-packages'
$torch=Get-ChildItem -LiteralPath $torchRoot -Filter 'torch-*.dist-info' | Select-Object -ExpandProperty Name
$template = @(
foreach($dir in @('E:\MosaicXIX\model','E:\MosaicXIX\model\tokenizer-compat')){
  $path=Join-Path $dir 'tokenizer_config.json'
  $obj=Get-Content -Raw -Encoding UTF8 -LiteralPath $path | ConvertFrom-Json
  if($obj.chat_template -is [string]){
    $digest=[Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($obj.chat_template))
    [pscustomobject]@{path=$path;sha256=([BitConverter]::ToString($digest).Replace('-','').ToLowerInvariant())}
  }
})
[pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');files=$items;python=$version;transformers=$transformers;torch=$torch;chat_template=$template} | ConvertTo-Json -Compress -Depth 6
'''


def ssh_ps(script, timeout):
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", "gpu-5070-ti",
           "powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]
    if sum(map(len, cmd)) >= 7500:
        compressor = zlib.compressobj(wbits=-15)
        blob = base64.b64encode(compressor.compress(script.encode()) + compressor.flush()).decode()
        wrapper = (
            "$m=[IO.MemoryStream]::new([Convert]::FromBase64String('" + blob + "'));"
            "$d=[IO.Compression.DeflateStream]::new($m,[IO.Compression.CompressionMode]::Decompress);"
            "& ([ScriptBlock]::Create([IO.StreamReader]::new($d).ReadToEnd()))"
        )
        cmd[-1] = base64.b64encode(wrapper.encode("utf-16le")).decode("ascii")
        if sum(map(len, cmd)) >= 7500:
            raise ValueError("Remote command exceeds Windows budget")
    reply = subprocess.run(cmd, capture_output=True, timeout=timeout)
    if reply.returncode:
        import html
        import re

        err = reply.stderr.decode("utf-8", errors="replace")
        errors = re.findall(r'<S S="Error">(.*?)</S>', err)
        detail = " ".join(html.unescape(e).replace("_x000D__x000A_", " ") for e in errors)
        raise RuntimeError(f"GPU SSH exit {reply.returncode}: {(detail or err)[:1200]}")
    return reply.stdout.decode("utf-8-sig").strip()


def collect_source():
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise RuntimeError("XXI archive SHA mismatch")
    with zipfile.ZipFile(ARCHIVE) as archive:
        manifest = json.loads(archive.read("mosaic21/ops/run01-launch.json"))
        binding = json.loads(archive.read("mosaic21/runner/open-binding.json"))
    roles = {"teacher_shard", "teacher_config", "bank", "recipe", "b1_reference",
             "runtime_entrypoints", "runtime_installation", "open_tokenized_source",
             "old_code_imports", "xix_runtime", "xx_runtime"}
    files = [x for x in manifest["files"] if x["role"] in roles]
    known = {row["path"] for row in files}
    for path, sha in binding["xx_inputs"].items():
        full = "E:/MosaicXX/" + path
        if full not in known:
            files.append({"path": full, "role": "xx_binding", "sha256": sha})
    return files


def check_batch(batch):
    # Chunking permits hashes over substantial old artifacts without command-line limits.
    expected = [{k: row[k] for k in ("path", "bytes", "sha256") if k in row}
                for row in batch]
    raw = json.dumps(expected, separators=(",", ":"))
    setup = "$Rows='" + raw.replace("'", "''") + "'|ConvertFrom-Json\n"
    compressor = zlib.compressobj(wbits=-15)
    payload = (setup + VERIFY).encode()
    blob = base64.b64encode(compressor.compress(payload) + compressor.flush()).decode()
    wrapper = (
        "$m=[IO.MemoryStream]::new([Convert]::FromBase64String('" + blob + "'));"
        "$d=[IO.Compression.DeflateStream]::new($m,[IO.Compression.CompressionMode]::Decompress);"
        "& ([ScriptBlock]::Create([IO.StreamReader]::new($d).ReadToEnd()))"
    )
    remote = json.loads(ssh_ps(wrapper, 1200))
    for row, source in zip(remote["files"], batch, strict=True):
        if row["path"] != source["path"]:
            raise RuntimeError("Inventory row order changed")
        row["role"] = source["role"]
        row["expected_sha256"] = source["sha256"]
    return remote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("small", "weights", "source"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = collect_source()
    if args.group == "source":
        expected = next(row["sha256"] for row in files if row["path"] == MODEL_CODE)
        command = (
            "[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false);"
            " [Convert]::ToBase64String([IO.File]::ReadAllBytes('" + MODEL_CODE + "'))"
        )
        source = base64.b64decode(ssh_ps(command, 30))
        if hashlib.sha256(source).hexdigest() != expected:
            raise RuntimeError("Installed model source SHA mismatch")
        args.output.write_bytes(source)
        print(expected)
        return
    selected = [x for x in files
                if (x["role"] in {"teacher_shard", "bank"}) == (args.group == "weights")]
    receipts = [check_batch(selected[i:i + 10]) for i in range(0, len(selected), 10)]
    result = {"source_archive_sha256": ARCHIVE_SHA, "group": args.group, "batches": receipts}
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(args.output)
    counts = collections.Counter(row["state"] for part in receipts for row in part["files"])
    print(args.output, counts)
    print({k: receipts[0][k] for k in ("python", "torch", "transformers", "chat_template")})
    if counts != {"match": len(selected)}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

