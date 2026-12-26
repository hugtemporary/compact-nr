# Gets LarpMoreBetter at the release this project patches, applies the patches of this folder and builds it.
#   powershell -ExecutionPolicy Bypass -File host\larp-more-better\setup.ps1 [-NoBuild] [-Force]
# Result: third_party\larp-more-better (branch compact-nr), target\release\larp.exe.
# Needs git and rustup (the checkout's rust-toolchain.toml names the toolchain; cargo installs it).
param([switch]$NoBuild, [switch]$Force)
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
$repo = 'https://github.com/larp-more-better/larp-more-better.git'
$base = '82a3657'                                     # release v0.8.1
$tree = Join-Path $root 'third_party\larp-more-better'
function Invoke-Git { & git @args; if ($LASTEXITCODE) { throw "git $($args -join ' ') failed" } }
if (!(Test-Path (Join-Path $tree '.git'))) {
    New-Item -ItemType Directory -Force (Split-Path $tree) | Out-Null
    Invoke-Git -c core.autocrlf=false clone $repo $tree
}
Push-Location $tree
try {
    if ((& git status --porcelain) -and !$Force) { throw "$tree has local changes; commit or stash them, or pass -Force to discard them" }
    Invoke-Git -c core.autocrlf=false checkout --force -B compact-nr $base
    Invoke-Git clean -fd -- crates apps
    foreach ($patch in Get-ChildItem (Join-Path $PSScriptRoot 'patches\*.patch') | Sort-Object Name) {
        Invoke-Git -c core.autocrlf=false apply --whitespace=nowarn $patch.FullName
        "applied $($patch.Name)"
    }
    if (!$NoBuild) {
        & cargo build --release -p larp
        if ($LASTEXITCODE) { throw 'cargo build failed' }
        Get-Item 'target\release\larp.exe' | Select-Object FullName, Length, LastWriteTime
    }
} finally { Pop-Location }
