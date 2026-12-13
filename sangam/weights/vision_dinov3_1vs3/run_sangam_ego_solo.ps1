param(
    [Parameter(Position = 0)]
    [string]$Checkpoint = "agent_5200018_frontttc40_lateral40_rand13_test12_r5100028.pt",

    [Parameter(Position = 1)]
    [string]$SpawnZone = "",

    [Parameter(Position = 2)]
    [int]$SpawnSlot = 1,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$repo = $env:MORAI_REPO
if ([string]::IsNullOrWhiteSpace($repo)) {
    $repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}
Set-Location $repo

function Resolve-Python {
    if (-not [string]::IsNullOrWhiteSpace($env:MORAI_PYTHON)) {
        return $env:MORAI_PYTHON
    }
    $candidates = @(
        (Join-Path $repo ".venv\Scripts\python.exe"),
        (Join-Path $env:USERPROFILE "AppData\Local\conda\envs\morai-rl\python.exe"),
        (Join-Path $env:USERPROFILE "AppData\Local\conda\envs\morai_rl\python.exe"),
        (Join-Path $env:USERPROFILE "miniconda3\envs\morai-rl\python.exe"),
        "C:\ProgramData\miniconda3\envs\morai-rl\python.exe",
        "C:\ProgramData\anaconda3\envs\morai-rl\python.exe"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        return $cmd.Source
    }
    throw "valid Python not found; set MORAI_PYTHON to the MORAI inference python.exe"
}

$python = Resolve-Python

if ($Checkpoint -match "^[A-Za-z]:[\\/]" -or $Checkpoint.StartsWith("\\") -or $Checkpoint.StartsWith("/") -or $Checkpoint -like "weights/*" -or $Checkpoint -like "weights\*") {
    $checkpointPath = $Checkpoint
} else {
    $checkpointPath = Join-Path "weights\vision_dinov3_1vs3" $Checkpoint
}
if (-not (Test-Path -LiteralPath $checkpointPath)) {
    Write-Error "checkpoint not found: $checkpointPath"
}

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = $env:MORAI_PYTHONPATH
if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
    $env:PYTHONPATH = $repo
}
$env:MORAI_FEATURES_MODE = "ghost"
$env:MORAI_TRANSFORM_RPY_ORDER = "1"
$env:MORAI_TRACK_DATA_PATH = Join-Path $repo "data\Sangam Track_MGeo_260223\sangam_pitzone_manual_mgeo.json"
$env:MORAI_PITIN_TRACK_DATA_PATH = Join-Path $repo "data\Sangam Track_MGeo_260223\sangam_pitin_manual_mgeo.json"
$spawnArgs = @()
$spawnLabel = "current"
if (-not [string]::IsNullOrWhiteSpace($SpawnZone)) {
    $zone = $SpawnZone.ToLowerInvariant()
    if ($zone -eq "current") {
        $zone = ""
    } elseif (($zone -ne "start") -and ($zone -ne "pit")) {
        Write-Error "SpawnZone must be omitted/current, start, or pit"
    }
    if (-not [string]::IsNullOrWhiteSpace($zone)) {
        $spawnJson = Join-Path $repo "data\starting_grid_10_v183.json"
        if ($zone -eq "pit") {
            $spawnJson = Join-Path $repo "data\pit_zone_spawn_10_v183.json"
        }
        $spawnArgs = @(
            "--spawn-pose-json", $spawnJson,
            "--spawn-slot", [string]$SpawnSlot,
            "--placement-repeats", "5",
            "--placement-settle-sec", "0.5"
        )
        $spawnLabel = "$zone slot=$SpawnSlot"
    }
}
Write-Host "[SangamEgoSolo] spawn=$spawnLabel"

$logDir = Join-Path "weights\vision_dinov3_1vs3" "log"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = Join-Path $logDir ("solo_ego_" + $timestamp + ".log")

$argv = @(
    "-u", "tools\run_gt7_vision_checkpoint_inference_realtime.py",
    "--features-mode", "ghost",
    "--checkpoint", $checkpointPath,
    "--host", "127.0.0.1",
    "--veh-info-base", "9090",
    "--camera-base", "9001",
    "--manual-base", "9091",
    "--hz", "60",
    "--policy-hz", "20",
    "--steer-interp", "linear",
    "--tick-source", "clock",
    "--manual-steer-scale", "1.0",
    "--deterministic",
    "--device", "cuda"
) + $spawnArgs + @(
    "--log-every", "1",
    "--perf-log-every", "30"
) + $ExtraArgs

$oldErrorActionPreference = $ErrorActionPreference
$exitCode = 0
try {
    # Torch/model loaders often write normal status messages to stderr. Keep
    # PowerShell from treating those messages as terminating process errors.
    $ErrorActionPreference = "Continue"
    & $python @argv 2>&1 |
        ForEach-Object {
            if ($_ -is [System.Management.Automation.ErrorRecord]) {
                $_.ToString()
            } else {
                $_
            }
        } |
        Tee-Object -FilePath $log
    $exitCode = $LASTEXITCODE
}
finally {
    $ErrorActionPreference = $oldErrorActionPreference
}
exit $exitCode
