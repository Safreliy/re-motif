@echo off
cd /d E:\MosaicXIX || exit /b 1
for %%a in (TEMP TMP HF_HOME PIP_CACHE_DIR CUDA_CACHE_PATH TORCH_HOME TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR XDG_CACHE_HOME TORCH_EXTENSIONS_DIR MPLCONFIGDIR) do set "%%a=E:\MosaicXIX\tmp\%%a"
rem Created by controller
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set PYTHONPATH=E:\MosaicXIX
D:\MosaicXI\env\Scripts\python.exe -B -I -u mosaic19\ops\telemetry.py %*
