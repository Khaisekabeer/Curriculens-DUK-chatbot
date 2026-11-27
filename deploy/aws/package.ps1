# ======================================================================
# Package CurricuLens for AWS EC2 Deployment
# Run from your local PowerShell:
#   .\deploy\aws\package.ps1
# ======================================================================
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

New-Item -ItemType Directory -Force dist | Out-Null
$out = "dist\curriculens-deploy.tar.gz"

$exclude = @(
  "__pycache__", ".pytest_cache", ".env",
  "data/vectordb", "data/bm25_index.pkl", "data/chunks.jsonl",
  "data/chat_logs", "data/logs", "data/placement_images", "data/finetune",
  "data/*.db", "data/*.db-wal", "data/*.db-shm"
)

$include = @(
  "Dockerfile", ".dockerignore", "requirements.txt",
  "duk_tutor", "evals", "deploy", "data",
  "crawl.py", "ingest.py", "chatbot.py", "evaluate.py", "app.py"
)

Write-Host "Creating deployment archive $out..." -ForegroundColor Yellow
$tarArgs = @("-czf", $out) + ($exclude | ForEach-Object { "--exclude=$_" }) + $include
tar.exe @tarArgs
if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }

$sizeMb = [math]::Round((Get-Item $out).Length / 1MB, 1)
Write-Host "Done! Created $out ($sizeMb MB)" -ForegroundColor Green
Write-Host ""
Write-Host "Next step - upload to your EC2 instance (replace with your .pem key path and EC2 Public IP):" -ForegroundColor Cyan
Write-Host "  scp -i C:\path\to\your-key.pem $out ubuntu@<YOUR-EC2-PUBLIC-IP>:~/"

