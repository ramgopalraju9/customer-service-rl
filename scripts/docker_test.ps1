#!/usr/bin/env pwsh
# docker_test.ps1 — Build, run, and validate the RL-CAS Docker container.
# Run in a FRESH PowerShell window:
#   .\scripts\docker_test.ps1

$ErrorActionPreference = "Continue"
$env:PATH += ";C:\Program Files\Docker\Docker\resources\bin"

Set-Location "C:\Users\prave\workspace\buildathon\2026\rl-cas"

# ── Load OPENAI_API_KEY from .env ─────────────────────────────────────────
$envFile = Join-Path $PWD ".env"
if (Test-Path $envFile) {
    Get-Content $envFile | ForEach-Object {
        if ($_ -match '^\s*([^#][^=]+)=(.*)$') {
            $key = $Matches[1].Trim()
            $val = $Matches[2].Trim().Trim('"')
            if ($key -eq "OPENAI_API_KEY" -and $val) {
                $env:OPENAI_API_KEY = $val
                Write-Host "  Loaded OPENAI_API_KEY from .env" -ForegroundColor Gray
            }
        }
    }
}
if (-not $env:OPENAI_API_KEY) {
    Write-Host "  WARNING: OPENAI_API_KEY not found in .env or environment!" -ForegroundColor Red
}

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "  RL-CAS Docker Build & Validation" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# ── Step 1: Clean up old container ────────────────────────────────────────
Write-Host "[Step 1/6] Cleaning up old containers..." -ForegroundColor Yellow
docker stop rl-cas-test 2>$null | Out-Null
docker rm rl-cas-test 2>$null | Out-Null
Write-Host "  Done.`n"

# ── Step 2: Build Docker image ────────────────────────────────────────────
Write-Host "[Step 2/6] Building Docker image..." -ForegroundColor Yellow
docker build -t rl-cas:latest .
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n  FAIL: Docker build failed!" -ForegroundColor Red
    exit 1
}
Write-Host "  PASS: Docker build succeeded.`n" -ForegroundColor Green

# ── Step 3: Run container ─────────────────────────────────────────────────
Write-Host "[Step 3/6] Starting container..." -ForegroundColor Yellow
docker run -d --name rl-cas-test -p 7860:7860 -e "OPENAI_API_KEY=$env:OPENAI_API_KEY" rl-cas:latest
if ($LASTEXITCODE -ne 0) {
    Write-Host "`n  FAIL: Container failed to start!" -ForegroundColor Red
    exit 1
}

# Wait for startup (mock backend + OpenEnv server)
Write-Host "  Waiting 30s for startup..."
Start-Sleep -Seconds 30

# Check container is running
$status = docker ps --filter "name=rl-cas-test" --format "{{.Status}}"
Write-Host "  Container status: $status"
if (-not $status) {
    Write-Host "  FAIL: Container not running!" -ForegroundColor Red
    Write-Host "`n  Container logs:" -ForegroundColor Yellow
    docker logs rl-cas-test 2>&1 | Select-Object -Last 30
    exit 1
}
Write-Host "  PASS: Container is running.`n" -ForegroundColor Green

# ── Step 4: Health check ──────────────────────────────────────────────────
Write-Host "[Step 4/6] Testing /health endpoint..." -ForegroundColor Yellow
try {
    $h = Invoke-WebRequest -Uri http://localhost:7860/health -UseBasicParsing -TimeoutSec 10
    Write-Host "  Response: $($h.Content)"
    Write-Host "  PASS: Health check OK.`n" -ForegroundColor Green
} catch {
    Write-Host "  FAIL: Health check failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "`n  Container logs:" -ForegroundColor Yellow
    docker logs rl-cas-test 2>&1 | Select-Object -Last 30
    exit 1
}

# ── Step 5: Full episode test (reset → step → step → state) ──────────────
Write-Host "[Step 5/6] Testing full episode (reset -> step -> step -> state)..." -ForegroundColor Yellow

# Reset
Write-Host "  POST /reset ..."
try {
    $r = Invoke-WebRequest -Uri http://localhost:7860/reset -Method POST -Body '{}' -ContentType 'application/json' -UseBasicParsing -TimeoutSec 15
    Write-Host "    Status: $($r.StatusCode) OK" -ForegroundColor Green
} catch {
    Write-Host "    FAIL: /reset failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "`n  Container logs:" -ForegroundColor Yellow
    docker logs rl-cas-test 2>&1 | Select-Object -Last 30
    exit 1
}

# Step: invoke_logistics_service (action 4)
Write-Host "  POST /step {action: {action_id: 4}} (invoke_logistics_service)..."
try {
    $s1 = Invoke-WebRequest -Uri http://localhost:7860/step -Method POST -Body '{"action": {"action_id": 4}}' -ContentType 'application/json' -UseBasicParsing -TimeoutSec 15
    $obs1 = $s1.Content | ConvertFrom-Json
    Write-Host "    done=$($obs1.done) reward=$($obs1.reward)" -ForegroundColor Green
} catch {
    Write-Host "    FAIL: /step failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# Step: resolve_query (action 7 - terminal)
Write-Host "  POST /step {action: {action_id: 7}} (resolve_query)..."
try {
    $s2 = Invoke-WebRequest -Uri http://localhost:7860/step -Method POST -Body '{"action": {"action_id": 7}}' -ContentType 'application/json' -UseBasicParsing -TimeoutSec 15
    $obs2 = $s2.Content | ConvertFrom-Json
    Write-Host "    done=$($obs2.done) reward=$($obs2.reward)" -ForegroundColor Green
} catch {
    Write-Host "    FAIL: /step(resolve) failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# State
Write-Host "  GET /state ..."
try {
    $st = Invoke-WebRequest -Uri http://localhost:7860/state -UseBasicParsing -TimeoutSec 10
    $state = $st.Content | ConvertFrom-Json
    Write-Host "    episode_id=$($state.episode_id) step_count=$($state.step_count)" -ForegroundColor Green
} catch {
    Write-Host "    FAIL: /state failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host "  PASS: Full episode completed.`n" -ForegroundColor Green

# ── Step 6: Schema check ─────────────────────────────────────────────────
Write-Host "[Step 6/6] Testing /schema endpoint..." -ForegroundColor Yellow
try {
    $sc = Invoke-WebRequest -Uri http://localhost:7860/schema -UseBasicParsing -TimeoutSec 10
    $schema = $sc.Content | ConvertFrom-Json
    Write-Host "  Action schema: action_id [0-12]"
    Write-Host "  Observation fields: $($schema.observation.properties.PSObject.Properties.Name.Count) fields"
    Write-Host "  PASS: Schema OK.`n" -ForegroundColor Green
} catch {
    Write-Host "  FAIL: /schema failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

# ── Summary ───────────────────────────────────────────────────────────────
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  ALL 6/6 CHECKS PASSED!" -ForegroundColor Green
Write-Host "  Container: rl-cas-test (port 7860)" -ForegroundColor Green
Write-Host "  Image: rl-cas:latest" -ForegroundColor Green
Write-Host "========================================`n" -ForegroundColor Cyan
Write-Host "To cleanup: docker stop rl-cas-test; docker rm rl-cas-test"
Write-Host "To run openenv validate: openenv validate`n"




