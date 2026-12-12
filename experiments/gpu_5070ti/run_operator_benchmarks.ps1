# Run after the time-budget series, from the dedicated Windows checkout root.
param(
    [Parameter(Mandatory = $true)] [string] $Data,
    [Parameter(Mandatory = $true)] [string] $Checkpoint,
    [string] $Python = '.venv\Scripts\python.exe',
    [string] $Output = 'scratch\inference-rtx-takeover'
)

$ErrorActionPreference = 'Stop'
$pythonExe = (Resolve-Path -LiteralPath $Python).Path
$dataArg = '"{0}"' -f (Resolve-Path -LiteralPath $Data).Path
$checkpointArg = '"{0}"' -f (Resolve-Path -LiteralPath $Checkpoint).Path
New-Item -Path $Output -ItemType Directory | Out-Null
$outDir = (Resolve-Path -LiteralPath $Output).Path
$statusPath = Join-Path $outDir 'operator-benchmarks-status.jsonl'

function Invoke-Probe([string] $Name, [string[]] $CommandArgs, [string] $StdoutName = "$Name.stdout.log") {
    $utc = [DateTimeOffset]::UtcNow
    $p = Start-Process -FilePath $pythonExe -ArgumentList $CommandArgs -PassThru -Wait -NoNewWindow `
        -RedirectStandardOutput (Join-Path $outDir $StdoutName) `
        -RedirectStandardError (Join-Path $outDir "$Name.stderr.log")
    $status = [ordered]@{
        name = $Name
        utc = $utc.ToString('o')
        wall_seconds = ([DateTimeOffset]::UtcNow - $utc).TotalSeconds
        exit_code = $p.ExitCode
    } | ConvertTo-Json -Compress
    $status | Add-Content -LiteralPath $statusPath -Encoding ASCII
    Write-Output $status
}

$inference = @('-u', '-m', 'experiments.inference.bench', '--device', 'cuda', '--precision', 'bf16', `
    '--checkpoint', $checkpointArg, '--batch', '1', '2', '--context', '256', '--warmup', '12', '--samples', '9', '--inner', '16')
Invoke-Probe 'inference-eager' ($inference + @('--out', ('"{0}"' -f (Join-Path $outDir 'cuda.json'))))

foreach ($precision in @('bf16', 'bf16-autocast')) {
    Invoke-Probe "validation-$precision" @('-u', '-m', 'experiments.inference.validation', '--device', 'cuda', '--precision', $precision, `
        '--data', $dataArg, '--checkpoint', $checkpointArg, '--out', ('"{0}"' -f (Join-Path $outDir "validation_cuda_$precision.json")))
}

Invoke-Probe 'inference-graphs' ($inference + @('--cuda-graphs', '--out', ('"{0}"' -f (Join-Path $outDir 'cuda_graphs.json'))))
Invoke-Probe 'inference-equivalence' @('-u', '-m', 'experiments.inference.check', '--device', 'cuda', '--out', `
    ('"{0}"' -f (Join-Path $outDir 'equivalence_cuda.json')))
Invoke-Probe 'hoisted-tests' @('-u', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_hoisted_shared8.py', '-v')
Invoke-Probe 'hoisted-bench' @('-u', '-m', 'experiments.bench_hoisted_shared8', '--device', 'cuda', '--batch', '32', '--context', `
    '256', '--warmup', '20', '--steps', '100', '--rounds', '3') 'hoisted_shared8_cuda.jsonl'
