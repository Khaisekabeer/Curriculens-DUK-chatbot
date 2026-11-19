# ======================================================================
# Pack what the server needs into dist\duk-tutor-deploy.tar.gz
#
#   .\deploy\oracle\package.ps1
#
# Included: code, Dockerfile, requirements, evals, deploy kit, the PDFs.
# NOT included: the search index (setup.sh rebuilds it on the server, so it
# always matches the server's library versions), virtualenvs, chat logs,
# .env files with your local settings, legacy code.
# ======================================================================
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path "$PSScriptRoot\..\..")

New-Item -ItemType Directory -Force dist | Out-Null
$out = "dist\duk-tutor-deploy.tar.gz"

$exclude = @(
  "__pycache__", ".pytest_cache", ".env",
  "data/vectordb", "data/bm25_index.pkl", "data/chunks.jsonl",
  "data/chat_logs", "data/logs", "data/placement_images", "data/finetune"
)
$include = @(
  "Dockerfile", ".dockerignore", "requirements.txt",
  "duk_tutor", "evals", "deploy", "data",
  "crawl.py", "ingest.py", "chatbot.py", "evaluate.py", "app.py"
)
$tarArgs = @("-czf", $out) + ($exclude | ForEach-Object { "--exclude=$_" }) + $include
tar.exe @tarArgs
if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }

$sizeMb = [math]::Round((Get-Item $out).Length / 1MB, 1)
Write-Host "Created $out ($sizeMb MB)" -ForegroundColor Green
Write-Host "Next: upload it (replace the key path and IP):"
Write-Host "  scp -i `$HOME\.ssh\oracle_duk $out ubuntu@<PUBLIC_IP>:~/" -ForegroundColor Cyan
