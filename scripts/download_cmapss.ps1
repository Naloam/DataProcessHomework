param(
  [string]$OutDir = "data/raw",
  # Official NASA Prognostics Data Repository mirror (S3)
  [string]$Url = "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$zipPath = Join-Path $OutDir "cmapss.zip"
Write-Host "Downloading C-MAPSS to $zipPath"

# Prefer curl.exe (more reliable TLS/redirect behavior on Windows), fall back to Invoke-WebRequest
try {
  curl.exe -L --fail --retry 5 --retry-delay 2 -o $zipPath $Url
} catch {
  Write-Warning "curl.exe download failed, falling back to Invoke-WebRequest. Error: $($_.Exception.Message)"
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  Invoke-WebRequest -Uri $Url -OutFile $zipPath
}

Write-Host "Extracting..."
Expand-Archive -Force -Path $zipPath -DestinationPath (Join-Path $OutDir "cmapss")

Write-Host "Extracting inner CMAPSSData.zip (if present)..."
$innerZip = Join-Path (Join-Path $OutDir "cmapss") "6. Turbofan Engine Degradation Simulation Data Set\CMAPSSData.zip"
$innerOut = Join-Path (Join-Path $OutDir "cmapss") "CMAPSSData"
if (Test-Path $innerZip) {
  Expand-Archive -Force -Path $innerZip -DestinationPath $innerOut
  Write-Host "Inner extracted to $innerOut"
}

Write-Host "Done. Contents:" 
Get-ChildItem -Recurse (Join-Path $OutDir "cmapss") | Select-Object -First 50 | Format-Table -AutoSize
