param(
    [Parameter(Position = 0)]
    [string]$EgoCheckpoint = "agent_5200018_frontttc40_lateral40_rand13_test12_r5100028.pt",

    [int]$PatchHeatmapPort = 0,
    [double]$PatchHeatmapDotThreshold = 0.5,
    [int]$PatchHeatmapDotRadius = 8,
    [ValidateSet("soft", "raw")]
    [string]$PatchHeatmapGateMode = "soft",
    [double]$PatchHeatmapGateThreshold = 0.5,
    [double]$PatchHeatmapGateSharpness = 20.0,
    [ValidateSet("", "current", "start", "pit")]
    [string]$EgoSpawnZone = "",
    [int]$EgoSpawnSlot = 1,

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

function Resolve-VisionCheckpoint([string]$path) {
    if ($path -match "^[A-Za-z]:[\\/]" -or $path.StartsWith("\\") -or $path.StartsWith("/")) {
        return $path
    }
    if ($path -like "weights/*" -or $path -like "weights\*") {
        return $path
    }
    return (Join-Path "weights\vision_dinov3_1vs3" $path)
}

function New-ProcessArgumentList([object[]]$BaseArgs, [object[]]$AdditionalArgs) {
    $items = New-Object System.Collections.Generic.List[string]
    foreach ($arg in $BaseArgs) {
        if ($null -ne $arg -and [string]$arg -ne "") {
            $items.Add([string]$arg)
        }
    }
    foreach ($arg in @($AdditionalArgs)) {
        if ($null -ne $arg -and [string]$arg -ne "") {
            $items.Add([string]$arg)
        }
    }
    return $items.ToArray()
}

function New-RandomProgresses([int]$Count, [double]$MinGap) {
    $values = @()
    $attempts = 0
    while (($values.Count -lt $Count) -and ($attempts -lt 5000)) {
        $attempts += 1
        $v = [double](Get-Random -Minimum 0 -Maximum 1000000) / 1000000.0
        $ok = $true
        foreach ($existing in $values) {
            $gap = [Math]::Abs($v - [double]$existing)
            $gap = [Math]::Min($gap, 1.0 - $gap)
            if ($gap -lt $MinGap) {
                $ok = $false
                break
            }
        }
        if ($ok) {
            $values += $v
        }
    }
    if ($values.Count -lt $Count) {
        throw "failed to sample random NPC spawn positions"
    }
    return $values
}

function Wait-ControllerStartup([System.Diagnostics.Process]$Process, [string]$LogPath, [int]$TimeoutSec) {
    $errPath = $LogPath + ".err"
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if ($Process.HasExited) {
            return
        }
        $logLen = 0
        $errLen = 0
        if (Test-Path -LiteralPath $LogPath) {
            $logLen = (Get-Item -LiteralPath $LogPath).Length
        }
        if (Test-Path -LiteralPath $errPath) {
            $errLen = (Get-Item -LiteralPath $errPath).Length
        }
        if (($logLen -gt 0) -or ($errLen -gt 0)) {
            return
        }
        Start-Sleep -Seconds 1
    }
}

$python = Resolve-Python
$egoPath = Resolve-VisionCheckpoint $EgoCheckpoint
if (-not (Test-Path -LiteralPath $egoPath)) {
    Write-Error "checkpoint not found: $egoPath"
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

$egoSpawnArgs = @()
$egoSpawnLabel = "current"
if (-not [string]::IsNullOrWhiteSpace($EgoSpawnZone) -and $EgoSpawnZone -ne "current") {
    $egoSpawnJson = Join-Path $repo "data\starting_grid_10_v183.json"
    if ($EgoSpawnZone -eq "pit") {
        $egoSpawnJson = Join-Path $repo "data\pit_zone_spawn_10_v183.json"
    }
    $egoSpawnArgs = @(
        "--spawn-pose-json", $egoSpawnJson,
        "--spawn-slot", [string]$EgoSpawnSlot,
        "--placement-repeats", "5",
        "--placement-settle-sec", "0.5"
    )
    $egoSpawnLabel = "$EgoSpawnZone slot=$EgoSpawnSlot"
}
Write-Host "[SangamCognitive] ego_spawn=$egoSpawnLabel npc=purepursuit"

Get-CimInstance Win32_Process |
    Where-Object {
        ($_.Name -like "python*.exe") -and
        ($_.CommandLine -like "*run_gt7_vision_checkpoint_inference_realtime.py*" -or
         $_.CommandLine -like "*run_purepursuit_npc_realtime.py*")
    } |
    ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }

$logDir = Join-Path "weights\vision_dinov3_1vs3" "log"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$children = New-Object System.Collections.Generic.List[System.Diagnostics.Process]

function Start-PurePursuitNpc(
    [int[]]$Speeds,
    [double[]]$SpawnProgresses
) {
    $log = Join-Path $logDir ("cognitive_" + $timestamp + "_purepursuit_npc.log")
    $progressText = ($SpawnProgresses | ForEach-Object {
        [string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F6}", $_)
    }) -join ","
    $speedText = ($Speeds | ForEach-Object { [string]$_ }) -join ","
    $procArgs = New-ProcessArgumentList @(
        "-u", "tools\run_purepursuit_npc_realtime.py",
        "--host", "127.0.0.1",
        "--npc-cars", "2,3,4,5,6",
        "--speeds-kmh", $speedText,
        "--veh-info-ports", "9112,9132,9152,9172,9192",
        "--manual-base", "9095",
        "--manual-stride", "2",
        "--transform-base", "9096",
        "--transform-stride", "2",
        "--hz", "30",
        "--spawn-progresses", $progressText,
        "--spawn-lateral-offsets-m", "0",
        "--spawn-transform-repeats", "5",
        "--spawn-settle-sec", "0.5",
        "--respawn-stuck",
        "--stuck-startup-grace-s", "8",
        "--stuck-seconds", "5",
        "--ego-veh-info-port", "0",
        "--log-every", "15"
    ) @()
    $p = Start-Process -FilePath $python -ArgumentList $procArgs -WorkingDirectory $repo -RedirectStandardOutput $log -RedirectStandardError ($log + ".err") -PassThru
    $children.Add($p)
    Wait-ControllerStartup -Process $p -LogPath $log -TimeoutSec 45
    Start-Sleep -Seconds 1
}

function Start-EgoCar(
    [string]$Checkpoint,
    [int]$VehInfoBase,
    [int]$CameraBase,
    [int]$ManualBase
) {
    $log = Join-Path $logDir ("cognitive_" + $timestamp + "_ego.log")
    $heatmapArgs = @()
    if ($PatchHeatmapPort -gt 0) {
        $heatmapArgs = @(
            "--patch-heatmap-port", [string]$PatchHeatmapPort,
            "--patch-heatmap-dot-threshold", ([string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F3}", $PatchHeatmapDotThreshold)),
            "--patch-heatmap-dot-radius", [string]$PatchHeatmapDotRadius,
            "--patch-heatmap-gate-mode", $PatchHeatmapGateMode,
            "--patch-heatmap-gate-threshold", ([string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F3}", $PatchHeatmapGateThreshold)),
            "--patch-heatmap-gate-sharpness", ([string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F3}", $PatchHeatmapGateSharpness))
        )
    }
    $procArgs = New-ProcessArgumentList @(
        "-u", "tools\run_gt7_vision_checkpoint_inference_realtime.py",
        "--features-mode", "ghost",
        "--checkpoint", $Checkpoint,
        "--host", "127.0.0.1",
        "--veh-info-base", [string]$VehInfoBase,
        "--camera-base", [string]$CameraBase,
        "--manual-base", [string]$ManualBase,
        "--hz", "60",
        "--policy-hz", "20",
        "--steer-interp", "linear",
        "--tick-source", "clock",
        "--manual-steer-scale", "1.0",
        "--deterministic",
        "--device", "cuda",
        "--log-every", "1",
        "--perf-log-every", "30"
    ) (@($egoSpawnArgs) + @($heatmapArgs) + @($ExtraArgs))
    $p = Start-Process -FilePath $python -ArgumentList $procArgs -WorkingDirectory $repo -RedirectStandardOutput $log -RedirectStandardError ($log + ".err") -PassThru
    $children.Add($p)
    return $p
}

try {
    $npcSpawnProgresses = New-RandomProgresses -Count 5 -MinGap 0.06
    $speeds = @(60, 70, 80, 100, 120)
    Start-PurePursuitNpc -Speeds $speeds -SpawnProgresses $npcSpawnProgresses

    Start-Sleep -Seconds 2
    $ego = Start-EgoCar -Checkpoint $egoPath -VehInfoBase 9090 -CameraBase 9001 -ManualBase 9091
    Wait-Process -Id $ego.Id
}
finally {
    foreach ($p in $children) {
        if ($null -ne $p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
