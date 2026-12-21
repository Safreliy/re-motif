"""Import the two staged diagnostic archives in the installed Python without loading a model."""
import json

from inventory import ssh_ps
from smoke_transport import HEADER


def main():
    script = HEADER + r'''
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:TEMP=Join-Path $root 'tmp'
$env:TMP=$env:TEMP
$python='D:/MosaicXI/env/Scripts/python.exe'
$proof=@'
import importlib
import json
from pathlib import Path
import sys

package = Path(sys.argv[1]).resolve(strict=True)
sys.path.insert(0, str(package))
modules = [importlib.import_module(name) for name in sys.argv[2:]]
assert all(Path(module.__file__).resolve().is_relative_to(package) for module in modules)
import torch
print(json.dumps({"package": package.name, "imports": [module.__name__ for module in modules],
                  "python": sys.version.split()[0], "torch": torch.__version__, "cuda_initialized": torch.cuda.is_initialized()}))
'@
$first=$proof | & $python -IB - (Join-Path $root 'P01-IDX8-DRIFT-02') mosaic22.c_spec.boundary mosaic22.c_spec.drift mosaic22.c_spec.drift_worker mosaic22.model.target
if($LASTEXITCODE -ne 0){throw 'Drift archive import failed on host'}
$second=$proof | & $python -IB - (Join-Path $root 'D02-CROP-ISOLATION-01') mosaic22.a_fp8.worker mosaic22.c_spec.crop_isolation mosaic22.c_spec.crop_isolation_worker mosaic22.model.target
if($LASTEXITCODE -ne 0){throw 'Crop archive import failed on host'}
@($first|ConvertFrom-Json; $second|ConvertFrom-Json) | ConvertTo-Json -Compress -Depth 4
'''
    evidence = json.loads(ssh_ps(script, 60))
    if len(evidence) != 2 or any(row["cuda_initialized"] for row in evidence):
        raise RuntimeError("Wrong import-only host evidence")
    print(json.dumps(evidence, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
