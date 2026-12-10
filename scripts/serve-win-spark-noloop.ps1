param(
    [string]$Model = "",
    [int]$Port = 8080,
    [string]$Host_ = "127.0.0.1",
    [int]$Ctx = 4096,
    [int]$GpuLayers = 99,
    [string]$BuildName = "build-win-cuda-sm_52-default",
    [switch]$NoFlashAttn,
    [string]$ExtraArgs = ""
)

# Serves the Spark-X2.6-1.7B no-loop GGUF on the native Windows CUDA build
# (GTX 970 / GM204 / Maxwell sm_52). Defaults are sized for the 4 GB card:
# all layers on the GPU, 4k context, FlashAttention on to shrink the KV cache.

$ErrorActionPreference = "Stop"

$repoRoot = $PSScriptRoot | Split-Path -Parent
$workspaceRoot = $repoRoot | Split-Path -Parent

$pkgDir = Join-Path $repoRoot "release-packages\$BuildName"
$serverExe = Join-Path $pkgDir "llama-server.exe"
if (-not (Test-Path $serverExe)) {
    $serverExe = Join-Path $repoRoot "$BuildName\bin\llama-server.exe"
}
if (-not (Test-Path $serverExe)) {
    Write-Host "[FAIL] llama-server.exe not found; run scripts\build-win-cuda-sm_52.ps1 -Package first"
    exit 1
}

if (-not $Model) {
    $candidates = @(
        (Join-Path $workspaceRoot "models\Spark-X2.6-1.7B-noloop-headrow-Q4_K_M.gguf"),
        (Join-Path $repoRoot "models\Spark-X2.6-1.7B-noloop-headrow-Q4_K_M.gguf"),
        (Join-Path $env:USERPROFILE "models\Spark-X2.6-1.7B-noloop-headrow-Q4_K_M.gguf")
    )
    $Model = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $Model) {
        Write-Host "[FAIL] Spark-X2.6-1.7B-noloop-headrow-Q4_K_M.gguf not found; pass -Model <path>"
        exit 1
    }
} elseif (-not (Test-Path $Model)) {
    Write-Host "[FAIL] Model not found: $Model"
    exit 1
}

# CUDA runtime DLLs are staged next to the exe, but keep the toolkit on PATH too.
$cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
if (Test-Path $cudaPath) {
    $env:PATH = "$cudaPath\bin;$env:PATH"
}

$args = @(
    "-m", $Model,
    "-ngl", "$GpuLayers",
    "-c", "$Ctx",
    "--host", $Host_,
    "--port", "$Port",
    "--jinja"
)
if (-not $NoFlashAttn) {
    $args += @("--flash-attn", "on")
}
if ($ExtraArgs) {
    $args += $ExtraArgs.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries)
}

Write-Host "========================================"
Write-Host "Spark-X2.6-1.7B noloop -> http://${Host_}:$Port"
Write-Host "Binary: $serverExe"
Write-Host "Model:  $Model"
Write-Host "Ctx:    $Ctx   GPU layers: $GpuLayers   FA: $(-not $NoFlashAttn)"
Write-Host "========================================"

& $serverExe @args
