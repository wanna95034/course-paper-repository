param(
    [int]$Port = 8000,
    [switch]$NoNeural
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Error "Virtual environment not found at $Py. Please create D-drive .venv first."
    exit 1
}

$DefaultCacheRoot = "D:\deepseekWorkspace\aiLastExam\.ai_cache"
if (Test-Path $DefaultCacheRoot) {
    if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $DefaultCacheRoot "huggingface" }
    if (-not $env:TORCH_HOME) { $env:TORCH_HOME = Join-Path $DefaultCacheRoot "torch" }
}
if (-not $env:HF_ENDPOINT) { $env:HF_ENDPOINT = "https://hf-mirror.com" }
if (-not $env:USE_HUB_KERNELS) { $env:USE_HUB_KERNELS = "NO" }
if ($NoNeural) {
    $env:KGQA_LOAD_NEURAL = "0"
}

Set-Location $Root
Write-Host "Starting KGQA-Hybrid FastAPI server at http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $Py -m uvicorn backend.app:app --app-dir $Root --host 127.0.0.1 --port $Port
