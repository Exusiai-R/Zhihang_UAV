param(
  [string]$ModelPath = "$PSScriptRoot\model\yolo26s_realview_v2_epoch60.onnx",
  [string]$Bind = "0.0.0.0",
  [int]$Port = 8765
)
$ErrorActionPreference = "Stop"
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "Run setup_windows.ps1 first" }
if (-not (Test-Path $ModelPath)) { throw "Model not found: $ModelPath" }
& $Python (Join-Path $PSScriptRoot "server.py") --model $ModelPath --bind $Bind --port $Port --confidence 0.25 --iou 0.50
