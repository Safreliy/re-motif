$ErrorActionPreference='Stop'
$r='D:\MosaicXIV'
$py=$env:MOSAIC14_PYTHON
if (-not $py) {
    throw 'Set MOSAIC14_PYTHON to the absolute path to Python on the internal disk.'
}
$modulePaths=@()
if ($env:MOSAIC14_SITE_PATHS) {
    $modulePaths=@($env:MOSAIC14_SITE_PATHS -split ';' | Where-Object { $_ })
}
foreach ($path in (@($r,$py) + $modulePaths)) {
    if (-not [IO.Path]::IsPathFullyQualified($path)) {
        throw "Expected an absolute local path: $path"
    }
    $resolved=(Resolve-Path -LiteralPath $path).ProviderPath
    for ($entry=Get-Item -LiteralPath $resolved -Force; $entry; $entry=if ($entry.PSIsContainer) { $entry.Parent } else { $entry.Directory }) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Reparse point in experiment path: $($entry.FullName)"
        }
    }
}
$app=$modulePaths -join ';'
cd $r
$env:Path="C:\Windows\System32;C:\Windows;$(Split-Path -Parent $py)"
$env:PYTHONPATH=$app
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
foreach($k in 'TEMP TMP CUDA_CACHE_PATH TORCH_HOME TORCHINDUCTOR_CACHE_DIR TORCH_EXTENSIONS_DIR TRITON_CACHE_DIR HF_HOME HF_HUB_CACHE HF_DATASETS_CACHE PIP_CACHE_DIR XDG_CACHE_HOME'.Split(' ')){
 $v="$r\cache\$k"
 [IO.Directory]::CreateDirectory($v)|Out-Null
 [Environment]::SetEnvironmentVariable($k,$v)
}
$env:HF_HUB_OFFLINE='1'
