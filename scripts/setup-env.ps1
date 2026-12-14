[CmdletBinding()]
param(
    [ValidateSet("Local", "Docker")][string]$Profile = "Local",
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$template = if ($Profile -eq "Docker") { ".env.docker.example" } else { ".env.example" }
if (-not (Test-Path $template)) { throw "Missing template: $template. Run this script from the DocGraph-AI project root." }
if ((Test-Path ".env") -and -not $Force) {
    throw ".env already exists. Edit it manually, or rerun with -Force to replace it. Back up custom values first."
}
Copy-Item $template ".env" -Force
Write-Host "Created .env from $template" -ForegroundColor Green
Write-Host "Next: notepad .env" -ForegroundColor Cyan
Write-Host "Set LLM_PROVIDER, LLM_BASE_URL and LLM_MODEL for one inference engine." -ForegroundColor Yellow
if ($Profile -eq "Docker") {
    Write-Host "Docker Desktop host inference URL uses host.docker.internal (already set in the template)." -ForegroundColor Yellow
}
