<#
.SYNOPSIS
    Checks every pack, rebuilds index.json and uploads the registry to its Hugging Face bucket.

.DESCRIPTION
    The registry folder mirrors the bucket. Uploading needs the Hugging Face CLI (`hf`) logged in with a token
    that can write to the bucket, or that token in HF_TOKEN.

.PARAMETER Bucket
    Destination bucket, "namespace/name".

.PARAMETER DryRun
    Check and rebuild index.json, then print the upload plan without uploading.

.PARAMETER Prune
    Also delete files in the bucket that are no longer in the registry folder.

.EXAMPLE
    ./registry/publish.ps1 -DryRun
    ./registry/publish.ps1
#>
[CmdletBinding()]
param(
    [string]$Bucket = 'michyaraque/dotsmith-loras',
    [switch]$DryRun,
    [switch]$Prune
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$workspace = Split-Path $root -Parent

if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
    throw 'The Hugging Face CLI is missing: pip install -U huggingface_hub'
}

Push-Location $workspace
try {
    cargo run --quiet --release -p dotsmith-engine -- registry $root
    if ($LASTEXITCODE -ne 0) { throw 'The registry did not pass its checks.' }
} finally {
    Pop-Location
}

$sync = @('buckets', 'sync', $root, "hf://buckets/$Bucket",
    '--exclude', 'publish.ps1', '--exclude', '.gitignore', '--exclude', '*.part')
if ($Prune) { $sync += '--delete' }
if ($DryRun) { $sync += '--dry-run' }

& hf @sync
if ($LASTEXITCODE -ne 0) { throw "Upload to $Bucket failed." }
