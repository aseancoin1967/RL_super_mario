param(
    [string[]]$Codes = @(),
    [int]$Seed = 1,
    [int]$TorchThreads = 4
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$Experiments = @(
    @{ Code = "A1";  Args = @("env.size=64", "model.obs_size=64") },
    @{ Code = "A2";  Args = @("env.size=96", "model.obs_size=96") },
    @{ Code = "A3";  Args = @("env.size=128", "model.obs_size=128") },
    @{ Code = "A4";  Args = @("env.frame_stack=1") },
    @{ Code = "A5";  Args = @("env.frame_stack=2") },
    @{ Code = "A6";  Args = @("env.frame_stack=8") },
    @{ Code = "A7";  Args = @("env.actions=right_only") },
    @{ Code = "A8";  Args = @("env.actions=complex") },
    @{ Code = "A9";  Args = @("env.actions=simple_down") },
    @{ Code = "A10"; Args = @("model.crop_hud=12") },
    @{ Code = "A11"; Args = @("model.frame_diff=true") },
    @{ Code = "A12"; Args = @("env.frame_skip=2") },
    @{ Code = "A13"; Args = @("env.frame_skip=8") },
    @{ Code = "A14"; Args = @("env.noop_max=0") },
    @{ Code = "A15"; Args = @("env.weights=[1.0,1.0,0.0,0.05,0.05]") },
    @{ Code = "A16"; Args = @("env.weights=[1.0,1.0,2.0,0.5,0.5]") }
)

if ($Codes.Count -gt 0) {
    $Filter = $Codes | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim().ToUpper() } | Where-Object { $_ }
    $Experiments = $Experiments | Where-Object { $Filter -contains $_.Code }
}

$BaseDir = "runs/1-1/thu-A"
New-Item -ItemType Directory -Path $BaseDir -Force | Out-Null

foreach ($Exp in $Experiments) {
    $Code = $Exp.Code
    $RunDir = "$BaseDir/thu-$Code-s$Seed"
    $EvalOut = "$RunDir/ket-qua-thu-$Code.json"
    $CkptPath = "$RunDir/checkpoints/step_003002368.pt"

    if (Test-Path $EvalOut) {
        Write-Host "[SKIP] $Code da co ket qua danh gia: $EvalOut" -ForegroundColor DarkGray
        continue
    }

    $LatestCkpt = Get-ChildItem -Path "$RunDir/checkpoints" -Filter "step_*.pt" -ErrorAction SilentlyContinue |
        Sort-Object Name |
        Select-Object -Last 1

    if (-not (Test-Path $CkptPath)) {
        Write-Host "`n=== [$Code] Bat dau train -> $RunDir ===" -ForegroundColor Cyan
        $TrainArgs = @(
            "-m", "mario_ppo.train",
            "run_dir=$RunDir",
            "seed=$Seed",
            "algo.total_steps=3000000",
            "algo.gamma=0.9",
            "torch_threads=$TorchThreads"
        ) + $Exp.Args

        if ($null -ne $LatestCkpt) {
            $ResumePath = "$RunDir/checkpoints/$($LatestCkpt.Name)"
            Write-Host "[RESUME] Chay tiep tu checkpoint: $ResumePath" -ForegroundColor Yellow
            $TrainArgs += "resume=$ResumePath"
        }

        & $Python @TrainArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Train that bai o $Code (exit code $LASTEXITCODE)"
        }
    } else {
        Write-Host "[INFO] $Code da co checkpoint $CkptPath, bo qua buoc train." -ForegroundColor Yellow
    }

    if (-not (Test-Path $CkptPath)) {
        $LatestCkpt = Get-ChildItem -Path "$RunDir/checkpoints" -Filter "step_*.pt" -ErrorAction SilentlyContinue |
            Sort-Object Name |
            Select-Object -Last 1
        if ($null -eq $LatestCkpt) {
            throw "Khong tim thay checkpoint trong $RunDir/checkpoints"
        }
        $CkptPath = $LatestCkpt.FullName
    }

    Write-Host "=== [$Code] Danh gia 20 luot -> $EvalOut ===" -ForegroundColor Green
    & $Python -m mario_ppo.evaluate --ckpt $CkptPath --episodes 20 --out $EvalOut
    if ($LASTEXITCODE -ne 0) {
        throw "Evaluate that bai o $Code (exit code $LASTEXITCODE)"
    }
}

Write-Host "`nHoan tat cac thi nghiem da chon!" -ForegroundColor Green
