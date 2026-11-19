<#
.SYNOPSIS
  One command to run the DUK Tutor: starts Ollama if needed, makes sure the
  model is downloaded, warms it up, then serves the web UI.

.EXAMPLE
  .\start.ps1                 # everything, using .env
  .\start.ps1 -Port 9000      # override the port
  .\start.ps1 -NoBrowser      # don't open a browser tab
  .\start.ps1 -Cli            # terminal chat instead of the web UI

  Or double-click start.bat.

.NOTES
  Steps:
    1. Load settings from .env (created from .env.example on first run)
    2. Find ollama.exe
    3. Start "ollama serve" in the background if nothing answers on DUK_OLLAMA_HOST
    4. Pull DUK_LLM_MODEL if it isn't downloaded yet
    5. Warm the model up (load it into GPU/RAM before the first question)
    6. Check the search index exists (data/vectordb, data/bm25_index.pkl)
    7. Run the web server (uvicorn) or the CLI until you press Ctrl+C
    8. Stop Ollama again, but only if this script started it
#>
[CmdletBinding()]
param(
  [int]$Port,
  [switch]$NoBrowser,
  [switch]$Cli
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

function Info($msg) { Write-Host "  $msg" }
function Step($msg) { Write-Host "`n> $msg" -ForegroundColor White }
function Ok($msg)   { Write-Host "  [ok] $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "  [!]  $msg" -ForegroundColor Yellow }
function Fail($msg) { Write-Host "  [x]  $msg" -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "  DUK Tutor launcher" -ForegroundColor White
Write-Host "  ------------------"

# ------------------------------------------------------------------
# 1. Settings: .env -> process environment
#    (python-dotenv / pydantic read .env too, but Ollama and this script need
#    the values as real environment variables)
# ------------------------------------------------------------------
Step "Loading settings"
$envFile = Join-Path $Root ".env"
if (-not (Test-Path $envFile)) {
  Copy-Item (Join-Path $Root ".env.example") $envFile
  Info "Created .env from .env.example. Edit it to change models or ports."
}
foreach ($line in Get-Content $envFile) {
  if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$') {
    $name, $value = $Matches[1], $Matches[2].Trim('"').Trim("'")
    # variables already set in the shell win over .env
    if (-not [Environment]::GetEnvironmentVariable($name, "Process")) {
      [Environment]::SetEnvironmentVariable($name, $value, "Process")
    }
  }
}

function Setting($name, $default) {
  $v = [Environment]::GetEnvironmentVariable($name, "Process")
  if ([string]::IsNullOrWhiteSpace($v)) { return $default } else { return $v }
}
function Flag($name, $default) { return (Setting $name $default) -match '^(1|true|yes|on)$' }

$OllamaHost = (Setting "DUK_OLLAMA_HOST" "http://localhost:11434").TrimEnd("/")
# The script's own requests use 127.0.0.1: "localhost" is tried over IPv6 (::1)
# first, Ollama listens on IPv4 only, and Windows retries a refused connection
# for ~2 s, so every health check timed out.
$Api = $OllamaHost -replace '//localhost', '//127.0.0.1'
$Model      = Setting "DUK_LLM_MODEL" "llama3.2:latest"
if (-not $Port) { $Port = [int](Setting "DUK_PORT" "8000") }
$OpenBrowser = (Flag "DUK_OPEN_BROWSER" "true") -and -not $NoBrowser -and -not $Cli
$Warmup      = Flag "DUK_WARMUP" "true"
$StopOnExit  = Flag "DUK_STOP_OLLAMA_ON_EXIT" "true"
Ok "model=$Model  ollama=$OllamaHost  port=$Port"

# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------
function Test-Ollama {
  try { Invoke-RestMethod "$Api/api/version" -TimeoutSec 2 | Out-Null; return $true }
  catch { return $false }
}

function Test-PortFree($p) {
  $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $p)
  try { $listener.Start(); $listener.Stop(); return $true } catch { return $false }
}

# ------------------------------------------------------------------
# 2. Find ollama.exe
# ------------------------------------------------------------------
Step "Checking Ollama"
$ollamaExe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollamaExe) {
  $candidate = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
  if (Test-Path $candidate) { $ollamaExe = $candidate }
}
$isLocalHost = $OllamaHost -match '^https?://(localhost|127\.0\.0\.1)(:|/|$)'

# ------------------------------------------------------------------
# 3. Start the server if it isn't answering
# ------------------------------------------------------------------
$startedOllama = $null
# Everything from here is inside try/finally so that any failure ("exit"
# included) still stops the Ollama server this script started.
try {
if (Test-Ollama) {
  Ok "Ollama is already running at $OllamaHost"
} elseif (-not $isLocalHost) {
  Fail "Ollama at $OllamaHost is not answering, and it's not on this machine, so it can't be started from here."
} elseif (-not $ollamaExe) {
  Fail "Ollama is not installed. Get it from https://ollama.com/download, then run this again."
} else {
  # OLLAMA_HOST tells "ollama serve" which address to listen on
  $env:OLLAMA_HOST = ($OllamaHost -replace '^https?://', '')
  $logDir = Join-Path $Root "data\logs"
  New-Item -ItemType Directory -Force $logDir | Out-Null
  $outLog = Join-Path $logDir "ollama.log"
  $errLog = Join-Path $logDir "ollama.err.log"

  Info "Starting 'ollama serve' in the background (logs: data\logs\ollama*.log)"
  $startedOllama = Start-Process -FilePath $ollamaExe -ArgumentList "serve" `
    -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $outLog -RedirectStandardError $errLog

  $deadline = (Get-Date).AddSeconds(60)
  while (-not (Test-Ollama)) {
    if ($startedOllama.HasExited) {
      Get-Content $errLog -Tail 15 -ErrorAction SilentlyContinue | ForEach-Object { Info $_ }
      Fail "ollama serve exited (code $($startedOllama.ExitCode)). See data\logs\ollama.err.log"
    }
    if ((Get-Date) -gt $deadline) { Fail "Ollama did not answer within 60 s. See data\logs\ollama.err.log" }
    Start-Sleep -Milliseconds 500
  }
  Ok "Ollama started (pid $($startedOllama.Id))"
}

  # ------------------------------------------------------------------
  # 4. Make sure the model is downloaded
  # ------------------------------------------------------------------
  Step "Checking model '$Model'"
  $tags = (Invoke-RestMethod "$Api/api/tags" -TimeoutSec 10).models.name
  # "llama3.2" means "llama3.2:latest" to Ollama
  $wanted = if ($Model -like "*:*") { $Model } else { "${Model}:latest" }
  if ($tags -contains $wanted) {
    Ok "Already downloaded"
  } elseif (-not $ollamaExe) {
    Fail "Model '$Model' is missing and there's no local ollama.exe to pull it. Run: ollama pull $Model"
  } else {
    Info "Downloading $Model (one time, can take a few minutes)..."
    & $ollamaExe pull $Model
    if ($LASTEXITCODE -ne 0) { Fail "ollama pull $Model failed" }
    Ok "Downloaded"
  }

  # ------------------------------------------------------------------
  # 5. Warm-up: an empty prompt makes Ollama load the weights now
  # ------------------------------------------------------------------
  if ($Warmup) {
    Step "Loading the model into memory"
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
      # Same num_ctx as the app (config.py), otherwise Ollama reloads the
      # model with a different KV-cache size on the first real question.
      $body = @{
        model = $Model; prompt = ""; keep_alive = (Setting "OLLAMA_KEEP_ALIVE" "30m")
        options = @{ num_ctx = [int](Setting "DUK_NUM_CTX" "4096") }
      } | ConvertTo-Json
      Invoke-RestMethod "$Api/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 180 | Out-Null
      $ps = (Invoke-RestMethod "$Api/api/ps" -TimeoutSec 5).models | Where-Object { $_.name -eq $wanted }
      $where = if ($ps -and $ps.size_vram -gt 0) {
        "{0:P0} on GPU" -f ($ps.size_vram / $ps.size)
      } else { "on CPU (slower: free some RAM/VRAM for the GPU)" }
      Ok ("Loaded in {0:N1} s, {1}" -f $sw.Elapsed.TotalSeconds, $where)
    } catch {
      # Ollama puts the real reason in the JSON body: {"error": "..."}
      $reason = $_.Exception.Message
      if ($_.ErrorDetails.Message) {
        try { $reason = ($_.ErrorDetails.Message | ConvertFrom-Json).error } catch { $reason = $_.ErrorDetails.Message }
      }
      Warn "Warm-up failed: $reason"
      if ($reason -match "out of memory|cudaMalloc|unable to allocate") {
        $os = Get-CimInstance Win32_OperatingSystem
        Warn ("Free RAM: {0:N1} of {1:N1} GB. Close heavy apps (IDEs, browsers) and run again." -f `
          ($os.FreePhysicalMemory / 1MB), ($os.TotalVisibleMemorySize / 1MB))
      }
      Warn "The app will still start; answers fail until the model can load."
    }
  }

  # ------------------------------------------------------------------
  # 6. Search index
  # ------------------------------------------------------------------
  Step "Checking the search index"
  if (-not (Test-Path "data\vectordb") -or -not (Test-Path "data\bm25_index.pkl")) {
    Fail "No index found. Build it first:  python ingest.py"
  }
  Ok "data\vectordb and data\bm25_index.pkl found"

  # ------------------------------------------------------------------
  # 7. Run the app
  # ------------------------------------------------------------------
  $python = (Get-Command python -ErrorAction SilentlyContinue).Source
  foreach ($venv in ".venv", "venv") {
    $p = Join-Path $Root "$venv\Scripts\python.exe"
    if (Test-Path $p) { $python = $p; break }
  }
  if (-not $python) { Fail "Python not found on PATH." }

  if ($Cli) {
    Step "Starting the terminal chat (Ctrl+C to quit)"
    & $python chatbot.py
  } else {
    if (-not (Test-PortFree $Port)) { Fail "Port $Port is already in use. Use -Port 8001 or set DUK_PORT in .env." }
    $url = "http://localhost:$Port"
    Step "Starting the web app at $url (Ctrl+C to stop)"
    Info "Loading the embedding and rerank models takes ~10-30 s before the page answers."

    if ($OpenBrowser) {
      # wait in the background until /api/health answers, then open the page
      Start-Job -ArgumentList $url, $Port -ScriptBlock {
        param($u, $p)
        for ($i = 0; $i -lt 180; $i++) {
          try { Invoke-RestMethod "http://127.0.0.1:$p/api/health" -TimeoutSec 3 | Out-Null; Start-Process $u; return } catch { Start-Sleep 1 }
        }
      } | Out-Null
    }

    & $python -m uvicorn app:app --host 127.0.0.1 --port $Port
  }
}
finally {
  # ------------------------------------------------------------------
  # 8. Clean up (runs on Ctrl+C too)
  # ------------------------------------------------------------------
  Get-Job | Remove-Job -Force -ErrorAction SilentlyContinue
  if ($startedOllama -and $StopOnExit -and -not $startedOllama.HasExited) {
    Write-Host "`n  Stopping the Ollama server this script started..."
    Stop-Process -Id $startedOllama.Id -Force -ErrorAction SilentlyContinue
    # ollama serve spawns runner processes; stop any that outlived it
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$($startedOllama.Id)" -ErrorAction SilentlyContinue |
      ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  }
}
