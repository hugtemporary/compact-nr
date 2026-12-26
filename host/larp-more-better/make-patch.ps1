# For a developer: writes this project's changes to LarpMoreBetter (working tree of third_party\larp-more-better
# against release v0.8.1) into patches\0001-compact-nr.patch.
$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
$tree = Join-Path $root 'third_party\larp-more-better'
$out = Join-Path $PSScriptRoot 'patches\0001-compact-nr.patch'
Push-Location $tree
try {
    & git add --intent-to-add -- crates apps | Out-Null     # new files appear in the diff; nothing is committed
    # The diff is taken with line endings normalized to LF (this checkout may hold CRLF files); setup.ps1 applies
    # it to a checkout made with core.autocrlf=false.
    & cmd.exe /d /c "git -c core.autocrlf=true diff --binary --no-color 82a3657 -- . > `"$out`" 2>nul"
    if ($LASTEXITCODE) { throw 'git diff failed' }
} finally { Pop-Location }
Get-Item $out | Select-Object Name, Length
