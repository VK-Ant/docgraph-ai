[CmdletBinding()]
param(
    [string]$ClusterName = "docgraph-ai",
    [string]$Image = "docgraph-ai:1.0.4",
    [switch]$RecreateCluster
)
$ErrorActionPreference = "Stop"

foreach ($tool in @("docker", "kind", "kubectl")) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        throw "Required command '$tool' was not found. Install Docker Desktop, kind, and kubectl first."
    }
}
docker info *> $null
if ($LASTEXITCODE -ne 0) { throw "Docker Desktop engine is not running. Start Docker Desktop and retry." }

$clusters = @(kind get clusters)
if ($RecreateCluster -and ($clusters -contains $ClusterName)) {
    kind delete cluster --name $ClusterName
    if ($LASTEXITCODE -ne 0) { throw "Could not delete kind cluster '$ClusterName'." }
    $clusters = @(kind get clusters)
}
if ($clusters -notcontains $ClusterName) {
    kind create cluster --name $ClusterName
    if ($LASTEXITCODE -ne 0) { throw "kind cluster creation failed." }
}

Write-Host "Building application image $Image ..." -ForegroundColor Cyan
docker build -t $Image .
if ($LASTEXITCODE -ne 0) { throw "Docker image build failed." }

Write-Host "Loading image into kind ..." -ForegroundColor Cyan
kind load docker-image $Image --name $ClusterName
if ($LASTEXITCODE -ne 0) { throw "Could not load image into kind." }

Write-Host "Applying Kubernetes manifests ..." -ForegroundColor Cyan
kubectl apply -k deploy/kubernetes
if ($LASTEXITCODE -ne 0) { throw "Kubernetes manifest apply failed." }

kubectl -n docgraph-ai rollout status deployment/backend --timeout=180s
if ($LASTEXITCODE -ne 0) { throw "Backend rollout did not become ready. Inspect: kubectl -n docgraph-ai describe pods" }
kubectl -n docgraph-ai rollout status deployment/frontend --timeout=180s
if ($LASTEXITCODE -ne 0) { throw "Frontend rollout did not become ready. Inspect: kubectl -n docgraph-ai describe pods" }

Write-Host "Deployment completed. Current resources:" -ForegroundColor Green
kubectl -n docgraph-ai get deployments,pods,services,pvc -o wide
Write-Host "Next: .\scripts\kind-smoke-test.ps1" -ForegroundColor Yellow
