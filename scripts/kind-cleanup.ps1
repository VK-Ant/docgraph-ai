[CmdletBinding()]
param([switch]$DeleteCluster, [string]$ClusterName = "docgraph-ai")
$ErrorActionPreference = "Stop"
kubectl delete -k deploy/kubernetes --ignore-not-found=true
if ($LASTEXITCODE -ne 0) { throw "Could not remove DocGraph AI Kubernetes resources." }
if ($DeleteCluster) {
    kind delete cluster --name $ClusterName
    if ($LASTEXITCODE -ne 0) { throw "Could not delete kind cluster '$ClusterName'." }
}
Write-Host "DocGraph AI Kubernetes resources removed." -ForegroundColor Green
