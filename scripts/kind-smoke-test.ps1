[CmdletBinding()]
param(
    [int]$BackendLocalPort = 18000,
    [int]$FrontendLocalPort = 18501,
    [switch]$TestInference,
    [ValidateSet("ollama", "vllm", "sglang")][string]$Provider = "ollama",
    [string]$InferenceBaseUrl = "",
    [string]$Model = "",
    [string]$Prompt = "Reply with exactly: DOCGRAPH_K8S_OK"
)
$ErrorActionPreference = "Stop"

function Start-PortForward([string]$Service, [int]$LocalPort, [int]$RemotePort, [string]$LogPath) {
    $proc = Start-Process -FilePath "kubectl" -ArgumentList @("-n", "docgraph-ai", "port-forward", "svc/$Service", "$LocalPort`:$RemotePort") -PassThru -WindowStyle Hidden -RedirectStandardOutput $LogPath -RedirectStandardError "$LogPath.err"
    return $proc
}
function Wait-Http([string]$Url, [int]$Seconds = 30) {
    $until = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $until) {
        try { return Invoke-RestMethod -Uri $Url -TimeoutSec 2 }
        catch { Start-Sleep -Milliseconds 700 }
    }
    throw "HTTP check failed: $Url. Check kubectl port-forward logs and Pod readiness."
}

kubectl -n docgraph-ai rollout status deployment/backend --timeout=120s
if ($LASTEXITCODE -ne 0) { throw "Backend is not ready." }
kubectl -n docgraph-ai rollout status deployment/frontend --timeout=120s
if ($LASTEXITCODE -ne 0) { throw "Frontend is not ready." }

$backendLog = Join-Path $env:TEMP "docgraph-backend-portforward.log"
$frontendLog = Join-Path $env:TEMP "docgraph-frontend-portforward.log"
$backendProc = $null; $frontendProc = $null
try {
    $backendProc = Start-PortForward "backend" $BackendLocalPort 8000 $backendLog
    $frontendProc = Start-PortForward "frontend" $FrontendLocalPort 8501 $frontendLog
    $backendHealth = Wait-Http "http://127.0.0.1:$BackendLocalPort/health"
    if ($backendHealth.status -ne "ok") { throw "Backend /health returned an unexpected payload." }
    $frontHealth = Wait-Http "http://127.0.0.1:$FrontendLocalPort/_stcore/health"
    if ($frontHealth -ne "ok") { throw "Streamlit health endpoint returned an unexpected payload: $frontHealth" }
    Write-Host "PASS: backend Service -> FastAPI /health" -ForegroundColor Green
    Write-Host "PASS: frontend Service -> Streamlit /_stcore/health" -ForegroundColor Green

    if ($TestInference) {
        if (-not $InferenceBaseUrl -or -not $Model) { throw "-TestInference requires -InferenceBaseUrl and -Model. Use a reachable URL that the backend Pod can access." }
        $headers = @{}
        if ($env:GATEWAY_API_TOKEN) { $headers.Authorization = "Bearer $env:GATEWAY_API_TOKEN" }
        $body = @{ prompt = $Prompt; provider = $Provider; base_url = $InferenceBaseUrl; model = $Model; temperature = 0.0 } | ConvertTo-Json
        $result = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:$BackendLocalPort/api/llm/generate" -Headers $headers -ContentType "application/json" -Body $body -TimeoutSec 240
        if (-not $result.response) { throw "Inference endpoint returned an empty response." }
        Write-Host "PASS: real inference request through Kubernetes backend ($Provider)." -ForegroundColor Green
        Write-Host "Model response: $($result.response)"
    }
}
finally {
    foreach ($proc in @($backendProc, $frontendProc)) {
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
    }
}

Write-Host "Kubernetes smoke tests passed." -ForegroundColor Green
Write-Host "For a real inference test, rerun with -TestInference -Provider <ollama|vllm|sglang> -InferenceBaseUrl <pod-reachable-url> -Model <model-id>."
