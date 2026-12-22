param(
    [string[]]$Codes = @("C1", "C2", "C3", "C4", "C5", "C7", "C8", "C10"),
    [switch]$SmokeTest
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $RepoRoot

$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "[LOI] Khong tim thay $Py. Hay chay 'uv sync' truoc." -ForegroundColor Red
    exit 1
}

$Runner = Join-Path $PSScriptRoot "runner_c.py"
if (-not (Test-Path $Runner)) {
    Write-Host "[LOI] Khong tim thay $Runner." -ForegroundColor Red
    exit 1
}

$NormalizedCodes = @()
foreach ($Raw in $Codes) {
    foreach ($Part in ($Raw -split ",")) {
        $C = $Part.Trim().ToUpper()
        if ($C -ne "") {
            $NormalizedCodes += $C
        }
    }
}
if ($NormalizedCodes.Count -eq 0) {
    Write-Host "[LOI] Danh sach -Codes rong." -ForegroundColor Red
    exit 1
}

$RunnerArgs = @(
    $Runner,
    "--runs-root", "runs",
    "--torch-threads", "4",
    "--hw-file", "hardware_info_local.txt",
    "--codes"
) + $NormalizedCodes

if ($SmokeTest) {
    $RunnerArgs += "--smoke-test"
}

& $Py @RunnerArgs
$Code = $LASTEXITCODE
if ($Code -ne 0) {
    Write-Host "[LOI] runner_c.py ket thuc voi exit code $Code." -ForegroundColor Red
    exit $Code
}
