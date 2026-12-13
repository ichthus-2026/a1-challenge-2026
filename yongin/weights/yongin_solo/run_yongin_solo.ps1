param(
    [Parameter(Position = 0)]
    [string]$Checkpoint,

    [Alias("h", "help")]
    [switch]$ShowHelp,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

if ($ShowHelp -or [string]::IsNullOrWhiteSpace($Checkpoint)) {
    @"
Usage:
  powershell -ExecutionPolicy Bypass -File C:\morai_submission\yongin\weights\yongin_solo\run_yongin_solo.ps1 <checkpoint.pt>
"@ | Write-Output
    exit 0
}

$repo = $env:MORAI_REPO
if ([string]::IsNullOrWhiteSpace($repo)) {
    $repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
}

$yonginRepo = $env:MORAI_YONGIN_REPO
if ([string]::IsNullOrWhiteSpace($yonginRepo)) {
    $yonginRepo = $repo
}

$python = $env:MORAI_PYTHON
if ([string]::IsNullOrWhiteSpace($python)) {
    $python = "python"
}

if ($Checkpoint -match "^[A-Za-z]:[\\/]" -or $Checkpoint.StartsWith("\\") -or $Checkpoint.StartsWith("/")) {
    $checkpointPath = $Checkpoint
} elseif ($Checkpoint -like "weights/*" -or $Checkpoint -like "weights\\*") {
    $checkpointPath = Join-Path $repo $Checkpoint
} else {
    $checkpointPath = Join-Path $repo (Join-Path "weights\yongin_solo" $Checkpoint)
}

if (-not (Test-Path -LiteralPath $checkpointPath)) {
    Write-Error "checkpoint not found: $checkpointPath"
}

if (-not (Test-Path -LiteralPath $yonginRepo)) {
    Write-Error "yongin origin/main repo not found: $yonginRepo"
}

Set-Location $yonginRepo

$logDir = Join-Path $repo (Join-Path "weights\yongin_solo" "log")
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$checkpointName = [System.IO.Path]::GetFileNameWithoutExtension($checkpointPath)
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss_fff"
$log = Join-Path $logDir ("yongin_solo_" + $timestamp + "_" + $checkpointName + ".log")

$instanceIdText = $env:MORAI_INSTANCE_ID
if ([string]::IsNullOrWhiteSpace($instanceIdText)) {
    $instanceIdText = "0"
}
$instanceId = [int]$instanceIdText

$vehInfoPort = $env:MORAI_VEH_INFO_PORT
if ([string]::IsNullOrWhiteSpace($vehInfoPort)) {
    $vehInfoPort = [string](9090 + 100 * $instanceId)
}

$manualPort = $env:MORAI_MANUAL_PORT
if ([string]::IsNullOrWhiteSpace($manualPort)) {
    $manualPort = [string](9091 + 100 * $instanceId)
}

$nativeCtrlPort = $env:MORAI_NATIVE_CTRL_PORT
if ([string]::IsNullOrWhiteSpace($nativeCtrlPort)) {
    $nativeCtrlPort = [string](20000 + 100 * $instanceId)
}

$hostIp = $env:MORAI_HOST
if ([string]::IsNullOrWhiteSpace($hostIp)) {
    $hostIp = "127.0.0.1"
}

$device = $env:MORAI_DEVICE
if ([string]::IsNullOrWhiteSpace($device)) {
    $device = "cuda"
}

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = $env:MORAI_PYTHONPATH
if ([string]::IsNullOrWhiteSpace($env:PYTHONPATH)) {
    $env:PYTHONPATH = $yonginRepo + ";" + $repo
}
$env:MORAI_FEATURES_MODE = "ghost"
$env:MORAI_TRACK_DATA_PATH = Join-Path $yonginRepo "data\Yongin Circuit_MGeo_260415\yongin_track_mgeo_total_area_road_lookahead.json"
$env:MORAI_PITIN_TRACK_DATA_PATH = Join-Path $yonginRepo "data\Yongin Circuit_MGeo_260415\yongin_pitin_track_lookahead_edit.json"

$configYaml = Join-Path $yonginRepo "configs\yongin_30hz_async_5h153_20env_variable_50sim30_uniform.yaml"

$argv = @(
    "-u", "tools\run_checkpoint_competition_variable.py",
    "--checkpoint", $checkpointPath,
    "--config-yaml", $configYaml,
    "--host", $hostIp,
    "--veh-info-port", $vehInfoPort,
    "--manual-port", $manualPort,
    "--steps", "0",
    "--initial-brake-s", "0",
    "--final-neutral-s", "0",
    "--deterministic",
    "--device", $device,
    "--log-every", "20",
    "--initial-vinfo-timeout-s", "0",
    "--initial-vinfo-log-every-s", "5"
) + $ExtraArgs

Write-Output "[yongin-solo] repo=$yonginRepo"
Write-Output "[yongin-solo] wrapper=vinfo_wait_native_stderr_fix_20260526"
Write-Output "[yongin-solo] checkpoint=$checkpointPath"
Write-Output "[yongin-solo] config=$configYaml"
Write-Output "[yongin-solo] veh_info=$hostIp`:$vehInfoPort manual=$hostIp`:$manualPort"
Write-Output "[yongin-solo] track=$env:MORAI_TRACK_DATA_PATH"
Write-Output "[yongin-solo] pitin_track=$env:MORAI_PITIN_TRACK_DATA_PATH"
$pythonCmd = Get-Command $python -ErrorAction Stop
Write-Output "[yongin-solo] python=$($pythonCmd.Source)"
Write-Output "[yongin-solo] log=$log"

# Native Python can write harmless warnings to stderr. With ErrorActionPreference=Stop,
# PowerShell can turn those stderr lines into NativeCommandError and abort the run.
$oldErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$hasNativeEap = Test-Path Variable:\PSNativeCommandUseErrorActionPreference
if ($hasNativeEap) {
    $oldNativeCommandUseErrorActionPreference = $PSNativeCommandUseErrorActionPreference
    $PSNativeCommandUseErrorActionPreference = $false
}
try {
    & $python @argv 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $log
    $pythonExitCode = $LASTEXITCODE
} finally {
    if ($hasNativeEap) {
        $PSNativeCommandUseErrorActionPreference = $oldNativeCommandUseErrorActionPreference
    }
    $ErrorActionPreference = $oldErrorActionPreference
}
if ($pythonExitCode -ne 0) {
    Write-Error "python exited with code $pythonExitCode"
}


