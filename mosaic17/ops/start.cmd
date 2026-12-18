@echo off
cd /d C:\MosaicXVII || exit /b 1
if not exist cache mkdir cache
for %%V in (TMP TEMP TMPDIR HF_HOME HF_DATASETS_CACHE HUGGINGFACE_HUB_CACHE TORCH_HOME TORCH_EXTENSIONS_DIR TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR CUDA_CACHE_PATH PIP_CACHE_DIR XDG_CACHE_HOME) do set "%%V=C:\MosaicXVII\cache"
set PYTHONDONTWRITEBYTECODE=1
set PYTHONUTF8=1
set HF_HUB_OFFLINE=1
set PYTHONPATH=C:\MosaicXVII
D:\MosaicXI\env\Scripts\python.exe -u mosaic17\ops\worker.py >> worker.log 2>&1
