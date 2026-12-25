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

$env:HF_HOME = "D:\deepseekWorkspace\aiLastExam\.ai_cache\huggingface"
$env:HF_ENDPOINT = "https://hf-mirror.com"
$env:TORCH_HOME = "D:\deepseekWorkspace\aiLastExam\.ai_cache\torch"
$env:USE_HUB_KERNELS = "NO"
if ($NoNeural) {
    $env:KGQA_LOAD_NEURAL = "0"
}

Write-Host "Starting KGQA-Hybrid FastAPI server at http://127.0.0.1:$Port ..." -ForegroundColor Cyan
& $Py -m uvicorn backend.app:app --host 127.0.0.1 --port $Port
