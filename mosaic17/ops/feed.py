"""Binary SSH to a local named pipe opened by the supervised evaluation."""
import base64
import subprocess
import sys

stage, = sys.argv[1:]
if stage not in ("dev", "sealed", "smoke"):
    raise ValueError("Invalid stage")
cmd = """
$ErrorActionPreference='Stop'
$p=[IO.Pipes.NamedPipeClientStream]::new('.', 'MosaicXVII_STAGE', [IO.Pipes.PipeDirection]::Out)
try { $p.Connect(60000); [Console]::OpenStandardInput().CopyTo($p); $p.Flush() }
finally { $p.Dispose() }
""".replace("STAGE", stage)
encoded = base64.b64encode(cmd.encode("utf-16le")).decode()
subprocess.run(["ssh", "-T", "gpu-5070-ti", "powershell -NoProfile -EncodedCommand " + encoded],
               check=True)
