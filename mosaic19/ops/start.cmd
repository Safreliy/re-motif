@echo off
cd /d E:\MosaicXIX || exit /b 1
for %%a in (TEMP TMP HF_HOME PIP_CACHE_DIR CUDA_CACHE_PATH TORCH_HOME TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR XDG_CACHE_HOME TORCH_EXTENSIONS_DIR MPLCONFIGDIR) do set "%%a=E:\MosaicXIX\tmp\%%a"
mkdir tmp\TEMP tmp\TMP 2>nul
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set PYTHONPATH=E:\MosaicXIX
D:\MosaicXI\env\Scripts\python.exe -u mosaic19\ops\host.py >>host.log 2>&1
