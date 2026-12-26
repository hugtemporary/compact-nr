# Regenerates PTX kernels, runs offline ptxas -v (zero-spill hard gate),
# regenerates docs/reports/ptxas_stats.md AND dll/src/ptx_embedded.h on EVERY run,
# checks for forbidden strings ("DLSS"/"NVIDIA") in emitted PTX, and verifies
# SHA-256 parity between docs/reports/ptxas_stats.md and dll/src/ptx_embedded.h.
#
#   -OutDir / -HeaderPath / -StatsMd   where to write (default: tools\ptx_gen\build, dll\src\ptx_embedded.h, docs\reports\ptxas_stats.md)
#   -Reuse <folder>   an earlier build (ptx\, cubin\ and headers\ next to each other). Kernels whose PTX comes out identical are taken from there.
#   Without ptxas the kernels are generated and embedded but NOT checked (registers, spills); the driver compiles PTX itself.
param(
    [string]$PtxasPath = "",
    [string]$TargetArch = "sm_75",
    [string]$OutDir = "",
    [string]$HeaderPath = "",
    [string]$StatsMd = "",
    [string]$Reuse = ""
)

$ErrorActionPreference = "Stop"
$genDir   = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent (Split-Path -Parent $genDir)
. (Join-Path $repoRoot "tools\find_tools.ps1")
if (-not $PtxasPath) { $PtxasPath = Find-NrPtxas }
$python = Find-NrPython
if (-not $python) { throw "Python not found: $($NrToolHelp.python -join ' - ')" }
if ($PtxasPath) { $env:NR_PTXAS = $PtxasPath }
else { Write-Host "NOTE: ptxas not found. Kernels are generated but NOT checked for spills and registers.`n      $($NrToolHelp.ptxas -join "`n      ")" }
if (-not $OutDir)     { $OutDir = Join-Path $genDir "build" }
if (-not $HeaderPath) { $HeaderPath = Join-Path $repoRoot "dll\src\ptx_embedded.h" }
if (-not $StatsMd)    { $StatsMd = Join-Path $repoRoot "docs\reports\ptxas_stats.md" }
$hdrPath = $HeaderPath
New-Item -ItemType Directory -Force -Path $OutDir, (Split-Path -Parent $HeaderPath), (Split-Path -Parent $StatsMd) | Out-Null
$old = @{}; $oldHeader = @{}
if ($Reuse) {
    foreach ($r in (Get-Content -Raw (Join-Path $Reuse "ptx\stats.json") | ConvertFrom-Json)) { $old[$r.Name] = $r }
    foreach ($part in ([System.IO.File]::ReadAllText((Join-Path $Reuse "headers\ptx_embedded.h")) -split "(?m)^(?=static const char kPtx_\w+_sha256)")) {
        if ($part -match "^static const char kPtx_(\w+)_sha256") { $oldHeader[$Matches[1]] = $part.TrimEnd("`n") + "`n" }
    }
}
$changed = @()

# Kernel manifest (name, script, extra python args)
$kernels = @(
    @{ Name = "trivial_scale_f16";           Script = "trivial_f16.py"; Args = @("--target", $TargetArch) },
    @{ Name = "grouped_mid_f16_ptx";         Script = "mlp_f16.py";     Args = @("--variant", "grouped_mid", "--target", $TargetArch) },
    @{ Name = "grouped_mid_f16_swz_old_ptx"; Script = "mlp_f16.py";     Args = @("--variant", "grouped_mid_swz_old", "--target", $TargetArch) },
    @{ Name = "mlp_split_l4_f16_ptx";        Script = "mlp_f16.py";     Args = @("--variant", "mlp_split_l4", "--target", $TargetArch) },
    @{ Name = "ffn_c32_f16_ptx";             Script = "ffn_f16.py";     Args = @("--variant", "bm128", "--target", $TargetArch) },
    @{ Name = "ffn_c32_f16_k16_ptx";         Script = "ffn_f16.py";     Args = @("--variant", "bm128", "--target", "sm_80", "--k-step", "16"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_c32_bm64_f16_ptx";        Script = "ffn_f16.py";     Args = @("--variant", "bm64", "--target", $TargetArch) },
    @{ Name = "window_attn_f16_ptx";         Script = "win_attn_f16.py"; Args = @("--target", $TargetArch);                                       Arch = $TargetArch; Threads = 128; AllowK16 = $false },
    @{ Name = "global_attn_f16_ptx";         Script = "glob_attn_f16.py"; Args = @("--target", $TargetArch, "--k-step", "8");                       Arch = $TargetArch; Threads = 128; AllowK16 = $false },
    @{ Name = "global_attn_f16_k16_ptx";     Script = "glob_attn_f16.py"; Args = @("--target", "sm_80", "--k-step", "16");                          Arch = "sm_80";     Threads = 128; AllowK16 = $true },
    @{ Name = "gemm_f16_64x128x32_ptx";      Script = "gemm_f16.py";     Args = @("--variant", "std", "--target", $TargetArch, "--k-step", "8");  Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_f16_64x128x32_sk_ptx";   Script = "gemm_f16.py";     Args = @("--variant", "sk", "--target", $TargetArch, "--k-step", "8");   Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_f16_64x128x32_k16_ptx";    Script = "gemm_f16.py";   Args = @("--variant", "std", "--target", "sm_80", "--k-step", "16");      Arch = "sm_80";     Threads = 256; AllowK16 = $true },
    @{ Name = "gemm_f16_64x128x32_k16_sk_ptx"; Script = "gemm_f16.py";   Args = @("--variant", "sk", "--target", "sm_80", "--k-step", "16");       Arch = "sm_80";     Threads = 256; AllowK16 = $true },
    @{ Name = "gemm_splitk_reduce_f16_ptx";  Script = "gemm_f16.py";     Args = @("--variant", "reduce", "--target", $TargetArch);                  Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "dwconv_blk_c32_f16_ptx";              Script = "dwconv_c32_f16.py"; Args = @("--target", $TargetArch);                                               Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_f16_64x128x32_k8_f16acc_ptx";     Script = "gemm_f16.py";       Args = @("--variant", "std", "--target", $TargetArch, "--k-step", "8",  "--accum", "f16"); Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_f16_64x128x32_k8_sk_f16acc_ptx";  Script = "gemm_f16.py";       Args = @("--variant", "sk",  "--target", $TargetArch, "--k-step", "8",  "--accum", "f16"); Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_f16_64x128x32_k16_f16acc_ptx";    Script = "gemm_f16.py";       Args = @("--variant", "std", "--target", "sm_80",     "--k-step", "16", "--accum", "f16"); Arch = "sm_80";     Threads = 256; AllowK16 = $true },
    @{ Name = "gemm_f16_64x128x32_k16_sk_f16acc_ptx"; Script = "gemm_f16.py";       Args = @("--variant", "sk",  "--target", "sm_80",     "--k-step", "16", "--accum", "f16"); Arch = "sm_80";     Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_c32_f16_k8_f16acc_ptx";            Script = "ffn_f16.py";        Args = @("--variant", "bm128", "--target", $TargetArch, "--k-step", "8",  "--accum", "f16"); Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_c32_f16_k16_f16acc_ptx";           Script = "ffn_f16.py";        Args = @("--variant", "bm128", "--target", "sm_80",     "--k-step", "16", "--accum", "f16"); Arch = "sm_80";     Threads = 256; AllowK16 = $true },
    @{ Name = "global_attn_f16_k8_f16acc_ptx";        Script = "glob_attn_f16.py";  Args = @("--target", $TargetArch, "--k-step", "8",  "--accum", "f16");           Arch = $TargetArch; Threads = 128; AllowK16 = $false },
    @{ Name = "global_attn_f16_k16_f16acc_ptx";       Script = "glob_attn_f16.py";  Args = @("--target", "sm_80",     "--k-step", "16", "--accum", "f16");           Arch = "sm_80";     Threads = 128; AllowK16 = $true },
    @{ Name = "dwconv_blk_c32_f16_k8_f16acc_ptx";     Script = "dwconv_c32_f16.py"; Args = @("--target", $TargetArch, "--k-step", "8",  "--accum", "f16");           Arch = $TargetArch; Threads = 256; AllowK16 = $false },
    @{ Name = "dwconv_blk_c32_f16_k16_f16acc_ptx";    Script = "dwconv_c32_f16.py"; Args = @("--target", "sm_80",     "--k-step", "16", "--accum", "f16");           Arch = "sm_80";     Threads = 256; AllowK16 = $true },
    @{ Name = "gemm_e4m3_128x128_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "d128", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_128x64_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "d64", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_pool_128x128_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "pool128", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_64x128x64_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "std", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_128x64_a8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "d64", "--io", "a8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_128x64_a8r8o8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "d64", "--io", "a8r8o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_pool_128x128_a8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "pool128", "--io", "a8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_pool_128x64_o8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "pool64", "--io", "o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_pool_128x64_a8o8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "pool64", "--io", "a8o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_64x128x64_a8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "std", "--io", "a8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_64x128x64_o8_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "std", "--io", "o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "block_c32_lift_avg_io8_e4m3_f16acc_ptx"; Script = "block_e4m3.py"; Args = @("--source", "lift", "--avg", "--io8", "--max-regs", "168", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "block_c32_std_io8_e4m3_f16acc_ptx"; Script = "block_e4m3.py"; Args = @("--source", "std", "--io8", "--max-regs", "168", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "block_c32_up_io8_e4m3_f16acc_ptx"; Script = "block_e4m3.py"; Args = @("--source", "up", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "block_c32_up_head_io8_e4m3_f16acc_ptx"; Script = "block_e4m3.py"; Args = @("--source", "up", "--head", "--io8", "--max-regs", "168", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_c64_only_io8_e4m3_f16acc_ptx"; Script = "mlp_e4m3.py"; Args = @("--variant", "c64_only", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_c64_value_io8_e4m3_f16acc_ptx"; Script = "mlp_e4m3.py"; Args = @("--variant", "c64_value", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_c64_up_only_io8_e4m3_f16acc_ptx"; Script = "mlp_e4m3.py"; Args = @("--variant", "c64_up_only", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true; MaxSpill = 24 },
    @{ Name = "mlp_split_l4_io8_e4m3_f16acc_ptx"; Script = "mlp_e4m3.py"; Args = @("--variant", "split_l4", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "window_attn_o8_e4m3_f16acc_ptx"; Script = "win_attn_e4m3.py"; Args = @("--o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "window_block_c64_io8_e4m3_f16acc_ptx"; Script = "win_attn_e4m3.py"; Args = @("--block-c64", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "dwconv3x3_io8_e4m3_f16acc_ptx"; Script = "dwconv_e4m3.py"; Args = @("--variant", "dw", "--io8", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_c32_e4m3_f16acc_ptx"; Script = "ffn_e4m3.py"; Args = @("--variant", "std", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_c32_lift_e4m3_f16acc_ptx"; Script = "ffn_e4m3.py"; Args = @("--variant", "lift", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_c32_std_f16_k16_ptx"; Script = "v2_f16.py"; Args = @("--variant", "std", "--k-step", "16", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_c32_lift_f16_k16_ptx"; Script = "v2_f16.py"; Args = @("--variant", "lift", "--k-step", "16", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_c32_up_f16_k16_ptx"; Script = "v2_f16.py"; Args = @("--variant", "up", "--k-step", "16", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "block_c32_lift_avg_f16_k16_ptx"; Script = "block_f16.py"; Args = @("--source", "lift", "--avg", "--max-regs", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "block_c32_std_f16_k16_ptx"; Script = "block_f16.py"; Args = @("--source", "std", "--max-regs", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 16 },
    @{ Name = "block_c32_up_f16_k16_ptx"; Script = "block_f16.py"; Args = @("--source", "up", "--max-regs", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 64 },
    @{ Name = "block_c32_up_head_f16_k16_ptx"; Script = "block_f16.py"; Args = @("--source", "up", "--head", "--max-regs", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 96 },
    @{ Name = "gemm_wide_f16_192x128_silu_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "f16", "--bm", "192", "--bn", "128", "--silu", "--target", "sm_80"); Arch = "sm_80"; Threads = 512; AllowK16 = $true },
    @{ Name = "gemm_wide_f16_192x128_part_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "f16", "--bm", "192", "--bn", "128", "--part", "--target", "sm_80"); Arch = "sm_80"; Threads = 512; AllowK16 = $true },
    @{ Name = "wide_sum_f16_ptx"; Script = "wide_gemm.py"; Args = @("--variant", "sum", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_wide_e4m3_192x128_silu_o8_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "e4m3", "--bm", "192", "--bn", "128", "--silu", "--o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 512; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_wide_e4m3_192x128_part_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "e4m3", "--bm", "192", "--bn", "128", "--part", "--target", "sm_89"); Arch = "sm_89"; Threads = 512; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_wide_e4m3_96x192_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "e4m3", "--bm", "96", "--bn", "192", "--target", "sm_89"); Arch = "sm_89"; Threads = 384; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "wide_sum_f16_o8_ptx"; Script = "wide_gemm.py"; Args = @("--variant", "sum", "--o8", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "gemm_e4m3_64x128x64_a8_dual_f16acc_ptx"; Script = "gemm_e4m3.py"; Args = @("--variant", "std", "--io", "a8", "--dual", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_row_c64_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "64", "--follow", "none", "--max-regs", "112", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_row_c64_value_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "64", "--follow", "value", "--max-regs", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_row_c64_up_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "64", "--follow", "none", "--up", "--max-regs", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 48 },
    @{ Name = "ffn_row_c128_value_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "value", "--max-regs", "200", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 32 },
    @{ Name = "ffn_row_c128_qkv_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "qkv", "--max-regs", "200", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_row_c128_up_qkv_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "qkv", "--up", "--max-regs", "200", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 72 },
    @{ Name = "ffn_row_c128_value_e4m3_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "value", "--max-regs", "128", "--prec", "e4m3", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_row_c128_qkv_e4m3_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "qkv", "--max-regs", "128", "--prec", "e4m3", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true; MaxSpill = 16 },
    @{ Name = "ffn_row_c128_up_qkv_e4m3_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "qkv", "--up", "--max-regs", "200", "--prec", "e4m3", "--target", "sm_89"); Arch = "sm_89"; Threads = 256; AllowK16 = $false; AllowFp8 = $true; MaxSpill = 16 },
    @{ Name = "ffn_row_c256_value_e4m3_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "256", "--follow", "value", "--max-regs", "168", "--prec", "e4m3", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true },
    @{ Name = "ffn_row_c256_qkv_e4m3_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "256", "--follow", "qkv", "--max-regs", "168", "--prec", "e4m3", "--target", "sm_89"); Arch = "sm_89"; Threads = 128; AllowK16 = $false; AllowFp8 = $true; MaxSpill = 32 },
    @{ Name = "gemm_wide_f16_192x128_res_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "f16", "--bm", "192", "--bn", "128", "--res", "--target", "sm_80"); Arch = "sm_80"; Threads = 512; AllowK16 = $true; MaxSpill = 16 },
    @{ Name = "gemm_wide_f16_96x128_res_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "f16", "--bm", "96", "--bn", "128", "--res", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true; MaxSpill = 16 },
    @{ Name = "gemm_wide_e4m3_192x128_res_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "e4m3", "--bm", "192", "--bn", "128", "--res", "--target", "sm_89"); Arch = "sm_89"; Threads = 512; AllowK16 = $false; AllowFp8 = $true; MaxSpill = 16 },
    @{ Name = "window_block_c64_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "win", "--max-regs", "168", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true },
    @{ Name = "dw_project_c64_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "dw_project", "--max-regs", "80", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true; MaxSpill = 48 },
    @{ Name = "dw_project_c128_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "dw_project", "--channels", "128", "--max-regs", "168", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true; MaxSpill = 64 },
    @{ Name = "global_attn_wide_f16_k16_ptx"; Script = "glob_wide.py"; Args = @("--max-regs", "80", "--target", "sm_80"); Arch = "sm_80"; Threads = 384; AllowK16 = $true; MaxSpill = 48 },
    @{ Name = "global_attn_wide_e4m3_ptx"; Script = "glob_wide.py"; Args = @("--prec", "e4m3", "--max-regs", "80", "--target", "sm_89"); Arch = "sm_89"; Threads = 384; AllowK16 = $false; AllowFp8 = $true; MaxSpill = 8 },
    @{ Name = "down_row_c32_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "down", "--channels", "32", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true },
    @{ Name = "down_row_c64_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "down", "--channels", "64", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true },
    @{ Name = "down_row_c128_f16_k16_ptx"; Script = "row_f16.py"; Args = @("--variant", "down", "--channels", "128", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true },
    @{ Name = "ffn_expmid_f16_k16_ptx"; Script = "v2_f16.py"; Args = @("--variant", "expmid", "--k-step", "16", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "ffn_expmid_fold_f16_k16_ptx"; Script = "v2_f16.py"; Args = @("--variant", "expmid_fold", "--k-step", "16", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "gemm_wide_f16_144x128_ptx"; Script = "wide_gemm.py"; Args = @("--prec", "f16", "--bm", "144", "--bn", "128", "--wide-stage", "--target", "sm_80"); Arch = "sm_80"; Threads = 384; AllowK16 = $true; MaxSpill = 16 },
    @{ Name = "ffn_c32_std_f16_k8_ptx"; Script = "v2_f16.py"; Args = @("--variant", "std", "--k-step", "8", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_c32_lift_f16_k8_ptx"; Script = "v2_f16.py"; Args = @("--variant", "lift", "--k-step", "8", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_c32_up_f16_k8_ptx"; Script = "v2_f16.py"; Args = @("--variant", "up", "--k-step", "8", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_expmid_f16_k8_ptx"; Script = "v2_f16.py"; Args = @("--variant", "expmid", "--k-step", "8", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwblk_c32_std_f16_k8_ptx"; Script = "dwconv_c32_f16.py"; Args = @("--mode", "std", "--k-step", "8", "--accum", "f16", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwblk_c32_avg_f16_k8_ptx"; Script = "dwconv_c32_f16.py"; Args = @("--mode", "avg", "--k-step", "8", "--accum", "f16", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwblk_c32_head_f16_k8_ptx"; Script = "dwconv_c32_f16.py"; Args = @("--mode", "head", "--k-step", "8", "--accum", "f16", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwconv3x3_f16x2_ptx"; Script = "v2_f16.py"; Args = @("--variant", "dw", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwconv3x3_f16x2_rows_ptx"; Script = "v2_f16.py"; Args = @("--variant", "dw_rows", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "window_attn_f16_k16_f16acc_ptx"; Script = "win_attn_f16.py"; Args = @("--k-step", "16", "--accum", "f16", "--target", "sm_80"); Arch = "sm_80"; Threads = 128; AllowK16 = $true },
    @{ Name = "mlp_split_l4_f16_k16_f16acc_ptx"; Script = "v2_f16.py"; Args = @("--variant", "split_l4", "--k-step", "16", "--target", "sm_80"); Arch = "sm_80"; Threads = 256; AllowK16 = $true },
    @{ Name = "window_attn_f16_k8_f16acc_ptx"; Script = "win_attn_f16.py"; Args = @("--k-step", "8", "--accum", "f16", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "mlp_split_l4_f16_k8_f16acc_ptx"; Script = "v2_f16.py"; Args = @("--variant", "split_l4", "--k-step", "8", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "gemm"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_lr_f16_k8_sk_ptx"; Script = "v2_lr.py"; Args = @("--variant", "gemm_sk"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_expmid_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "expmid"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "mlp_split_l4_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "split_l4"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwblk_c32_std_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "dw_std"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwblk_c32_avg_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "dw_avg"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwblk_c32_head_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "dw_head"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "window_attn_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "win"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "global_attn_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "glob"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "ffn_c32_lift_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "lift"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_c32_up_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "up"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwconv3x3_lr_f16x2_ptx"; Script = "v2_lr.py"; Args = @("--variant", "dw3x3"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "dwconv3x3_lr_f16x2_rows_ptx"; Script = "v2_lr.py"; Args = @("--variant", "dw3x3_rows"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_c32_lift_folded_lr_f16_k8_ptx"; Script = "v2_lr.py"; Args = @("--variant", "lift_folded"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_staged_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "plain", "--staged", "--max-regs", "64"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "plain"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_staged_silu_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "silu", "--staged", "--max-regs", "64"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_silu_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "silu"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_staged_res_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "res", "--staged", "--max-regs", "64"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_res_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "res"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_staged_part_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "part", "--staged", "--max-regs", "64"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "gemm_frag_f16_k8_128x64_part_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "part"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_expmid_frag_f16_k8_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "expmid", "--max-regs", "72"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_expmid_frag_fold_f16_k8_ptx"; Script = "frag_gemm.py"; Args = @("--mode", "expmid_fold", "--max-regs", "72"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_row_c64_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "64", "--follow", "none", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_row_c64_value_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "64", "--follow", "value", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_row_c64_up_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "64", "--follow", "none", "--up", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_row_c128_value_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "value", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_row_c128_qkv_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "qkv", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_row_c128_up_qkv_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "ffn", "--channels", "128", "--follow", "qkv", "--up", "--max-regs", "128", "--target", "sm_75"); Arch = "sm_75"; Threads = 256; AllowK16 = $false; MaxSpill = 200 },
    @{ Name = "window_block_c64_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "win", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "dw_project_c64_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "dw_project", "--channels", "64", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "dw_project_c128_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "dw_project", "--channels", "128", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "down_row_c32_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "down", "--channels", "32", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "down_row_c64_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "down", "--channels", "64", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "down_row_c128_f16_k8_ptx"; Script = "row_f16.py"; Args = @("--variant", "down", "--channels", "128", "--target", "sm_75"); Arch = "sm_75"; Threads = 128; AllowK16 = $false },
    @{ Name = "gemm_i8_k16_ptx"; Script = "v2_i8.py"; Args = @("--variant", "gemm"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "ffn_expmid_i8_k16_ptx"; Script = "v2_i8.py"; Args = @("--variant", "expmid"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "mlp_split_l4_i8_k16_ptx"; Script = "v2_i8.py"; Args = @("--variant", "split_l4"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "upsample_add_f16_rows_ptx"; Script = "resample_f16.py"; Args = @("--target", $TargetArch, "--rows"); Arch = "sm_75"; Threads = 256; AllowK16 = $false },
    @{ Name = "upsample_add_f16_ptx"; Script = "resample_f16.py"; Args = @("--target", $TargetArch); Arch = $TargetArch; Threads = 256; AllowK16 = $false }
)

$ptxasVer = if ($PtxasPath) { ((& $PtxasPath --version 2>&1) | Select-String -Pattern "release " | Select-Object -First 1).Line.Trim() } else { "NOT CHECKED, ptxas missing" }

function Parse-PtxasStats([string]$text) {
    $regs = "N/A"; $smem = "0"; $cmem = "0"; $stack = "0"; $spillSt = -1; $spillLd = -1
    if ($text -match "(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads") {
        $stack = $Matches[1]
        $spillSt = [int]$Matches[2]
        $spillLd = [int]$Matches[3]
    }
    if ($text -match "Used\s+(\d+)\s+registers") { $regs = $Matches[1] }
    if ($text -match "(\d+)\s+bytes smem") { $smem = $Matches[1] }
    if ($text -match "(\d+)\s+bytes cmem\[0\]") { $cmem = $Matches[1] }
    return @{ Regs = $regs; Smem = $smem; Cmem = $cmem; Stack = $stack; SpillSt = $spillSt; SpillLd = $spillLd }
}

function Get-CtasPerSm([string]$arch, [int]$regs, [int]$smemBytes, [int]$threads) {
    $maxThr = 2048; $maxCta = 32; $maxSmem = 167936 # sm_80 default max opt-in
    if ($arch -eq "sm_120") { $maxThr = 1536; $maxCta = 24; $maxSmem = 101376 }
    elseif ($arch -eq "sm_75") { $maxThr = 1024; $maxCta = 16; $maxSmem = 65536 }
    $byThr = [int][Math]::Floor($maxThr / $threads)
    $regsPerWarp = [int]([Math]::Ceiling($regs / 8.0) * 8) * 32
    $warpsPerBlock = [int]($threads / 32)
    $regsPerBlock = $regsPerWarp * $warpsPerBlock
    $byReg = if ($regsPerBlock -gt 0) { [int][Math]::Floor(65536 / $regsPerBlock) } else { $maxCta }
    $bySmem = if ($smemBytes -gt 0) { [int][Math]::Floor($maxSmem / $smemBytes) } else { $maxCta }
    return [int][Math]::Min([Math]::Min($maxCta, $byThr), [Math]::Min($byReg, $bySmem))
}

$rows = @()
$headerLines = @(
    "#pragma once",
    "// AUTO-GENERATED by tools/ptx_gen/build_ptx.ps1. Do not edit manually.",
    "// Embedded PTX modules (target=$TargetArch, assembled & verified with $ptxasVer).",
    "#include <cstddef>",
    ""
)

foreach ($k in $kernels) {
    $ptxFile = Join-Path $outDir "$($k.Name).ptx"
    $kArch = if ($k.ContainsKey("Arch")) { $k.Arch } else { $TargetArch }
    $kAllowK16 = if ($k.ContainsKey("AllowK16")) { [bool]$k.AllowK16 } else { $false }
    $kAllowFp8 = if ($k.ContainsKey("AllowFp8")) { [bool]$k.AllowFp8 } else { $false }
    $kThreads = if ($k.ContainsKey("Threads")) { [int]$k.Threads } else { 256 }
    $cubin   = Join-Path $outDir "$($k.Name).$kArch.cubin"
    $script  = Join-Path $genDir $k.Script

    # Regenerate PTX from Python template
    $emittedName = "$(& $python $script $ptxFile @($k.Args))".Trim()
    if ($LASTEXITCODE -ne 0 -or $emittedName -ne $k.Name) {
        throw "PTX generation failed for $($k.Name) (got '$emittedName', exit=$LASTEXITCODE)"
    }

    $ptxText = [System.IO.File]::ReadAllText($ptxFile, [System.Text.Encoding]::UTF8)

    # Hygiene gate: forbid "DLSS" or "NVIDIA" anywhere in emitted PTX
    if ($ptxText -imatch "dlss|nvidia") {
        throw "HYGIENE GATE FAILED: forbidden string found in emitted PTX for $($k.Name)"
    }

    # Forbidden-op gate (strip // comments first)
    $ptxCode = (($ptxText -split "`r?`n") | Where-Object { $_ -notmatch "^\s*//" }) -join "`n"
    $forbiddenCommon = @(
        @{ Name = "cp.async";            Rx = "\bcp\.async\b" },
        @{ Name = "wgmma";               Rx = "\bwgmma\b" },
        @{ Name = "TMA";                 Rx = "cp\.async\.bulk|tensor\.tiled" },
        @{ Name = "FP8 (e4m3/e5m2)";     Rx = "\be4m3\b|\be5m2\b" },
        @{ Name = "bf16";                Rx = "\bbf16\b" },
        @{ Name = "tcgen";               Rx = "\btcgen" },
        @{ Name = "cvt.rn.f16x2.f32";    Rx = "cvt\.rn\.f16x2\.f32" },
        @{ Name = "f16x2 min/max";       Rx = "\b(min|max)\..*f16x2\b" }
    )
    foreach ($fo in $forbiddenCommon) {
        if ($kAllowFp8 -and $fo.Name -eq "FP8 (e4m3/e5m2)") { continue }
        if ($kArch -ne "sm_75" -and $fo.Name -in @("f16x2 min/max", "cp.async")) { continue }   # sm_80+ ops
        if ($ptxCode -match $fo.Rx) {
            throw "FORBIDDEN-OP GATE FAILED for $($k.Name) ($kArch): found $($fo.Name)"
        }
    }
    # V1 gate: an FP8 kernel may only contain E4M3 matmuls
    if ($kAllowFp8 -and ($ptxCode -match "mma\.sync\.aligned\.m16n8k(8|16)\b|\.f16\.f16\.f16\.f(16|32)")) {
        throw "V1 GATE FAILED for $($k.Name) ($kArch): found an FP16 matmul"
    }
    if (-not $kAllowK16 -and ($ptxCode -match "mma\.sync\.aligned\.m16n8k16")) {
        throw "FORBIDDEN-OP GATE FAILED for $($k.Name) ($kArch): found m16n8k16"
    }

    $sha = (Get-FileHash -Path $ptxFile -Algorithm SHA256).Hash.ToUpperInvariant()

    if ($old.ContainsKey($k.Name) -and $old[$k.Name].Sha256 -eq $sha -and $oldHeader.ContainsKey($k.Name)) {
        $rows += $old[$k.Name]
        Copy-Item (Join-Path $Reuse "cubin\$($k.Name).*.cubin") $outDir -Force
        $headerLines += $oldHeader[$k.Name]
        continue
    }
    $changed += $k.Name
    $st = $st120 = @{ Regs = "N/A"; Smem = "0"; Cmem = "0"; Stack = "0"; SpillSt = "?"; SpillLd = "?" }
    if ($PtxasPath) {
    # Assemble with ptxas -v (Windows PowerShell treats stderr info lines cleanly via 2>&1)
    $oldEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $ptxasOut = (& $PtxasPath -v "-arch=$kArch" $ptxFile -o $cubin 2>&1 | Out-String)
    $ptxasRc = $LASTEXITCODE
    $ErrorActionPreference = $oldEap
    if ($ptxasRc -ne 0) {
        throw "ptxas failed for $($k.Name) (-arch=$kArch, exit=$ptxasRc):`n$ptxasOut"
    }
    $st = Parse-PtxasStats $ptxasOut
    if ($st.SpillSt -lt 0 -or $st.SpillLd -lt 0) {
        throw "Failed to parse spill stats from ptxas -v for $($k.Name):`n$ptxasOut"
    }
    # MaxSpill: bytes a kernel may spill, only set where fitting two blocks per SM was measured to be faster than no spills
    $maxSpill = if ($k.MaxSpill) { $k.MaxSpill } else { 0 }
    if ($st.SpillSt -gt $maxSpill -or $st.SpillLd -gt 2 * $maxSpill) {
        throw "ZERO-SPILL GATE FAILED for $($k.Name): spill stores=$($st.SpillSt), spill loads=$($st.SpillLd)"
    }

    # Cross-check with sm_120 (verify forward compatibility cleanly)
    $oldEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $cubin120 = Join-Path $outDir "$($k.Name).sm_120.cubin"
    # The engine drops the Turing register limit of sm_75 kernels (one keeps 128) on newer GPUs: check what really gets loaded there.
    $ptx120 = $ptxFile
    if ($kArch -eq "sm_75" -and $ptxText -match "(?m)^\.maxnreg ") {
        $ptx120 = Join-Path $outDir "$($k.Name).uncapped.tmp"
        [System.IO.File]::WriteAllText($ptx120, ($ptxText -replace "(?m)^\.maxnreg \d+", $(if ($k.Name -eq "mlp_split_l4_i8_k16_ptx") { ".maxnreg 128" } else { "" })), (New-Object System.Text.UTF8Encoding($false)))
    }
    $ptxas120Out = (& $PtxasPath -v "-arch=sm_120" $ptx120 -o $cubin120 2>&1 | Out-String)
    $ptxas120Rc = $LASTEXITCODE
    $ErrorActionPreference = $oldEap
    if ($ptxas120Rc -ne 0) {
        throw "ptxas sm_120 check failed for $($k.Name) (exit=$ptxas120Rc):`n$ptxas120Out"
    }
    $st120 = Parse-PtxasStats $ptxas120Out
    if ($st120.SpillSt -gt $maxSpill -or $st120.SpillLd -gt 2 * $maxSpill) {
        throw "ZERO-SPILL GATE FAILED (sm_120) for $($k.Name): spill stores=$($st120.SpillSt), spill loads=$($st120.SpillLd)"
    }
    }

    $ctaOwn = if ($st.Regs -ne "N/A") { Get-CtasPerSm $kArch ([int]$st.Regs) ([int]$st.Smem) $kThreads } else { 0 }
    $cta120 = if ($st120.Regs -ne "N/A") { Get-CtasPerSm "sm_120" ([int]$st120.Regs) ([int]$st120.Smem) $kThreads } else { 0 }

    $rows += [PSCustomObject]@{
        Name = $k.Name; Target = $kArch; Bytes = $ptxText.Length; Sha256 = $sha
        Regs = $st.Regs; Smem = $st.Smem; Cmem = $st.Cmem; Stack = $st.Stack
        SpillSt = $st.SpillSt; SpillLd = $st.SpillLd; CtaOwn = $ctaOwn
        Regs120 = $st120.Regs; Smem120 = $st120.Smem; Spill120 = "$($st120.SpillSt)/$($st120.SpillLd)"; Cta120 = $cta120
    }

    # Emit as NUL-terminated byte array to avoid MSVC's 16,380-byte string literal limit (C2026).
    $ptxBytes = [System.Text.Encoding]::UTF8.GetBytes($ptxText)
    $headerLines += "static const char kPtx_$($k.Name)_sha256[] = `"$sha`";"
    $headerLines += "static const unsigned char kPtx_$($k.Name)_raw[] = {"
    $sb = New-Object System.Text.StringBuilder
    for ($bi = 0; $bi -lt $ptxBytes.Length; $bi++) {
        if (($bi % 24) -eq 0) { [void]$sb.Append("  ") }
        [void]$sb.Append("0x{0:X2}," -f $ptxBytes[$bi])
        if ((($bi + 1) % 24) -eq 0 -or $bi -eq ($ptxBytes.Length - 1)) { [void]$sb.Append("`n") }
    }
    [void]$sb.Append("  0x00`n")
    $headerLines += $sb.ToString().TrimEnd("`n")
    $headerLines += "};"
    $headerLines += "static const char* const kPtx_$($k.Name) = reinterpret_cast<const char*>(kPtx_$($k.Name)_raw);"
    $headerLines += "static const size_t kPtx_$($k.Name)_bytes = sizeof(kPtx_$($k.Name)_raw); // includes NUL"
    $headerLines += ""
}

# Path gate: the engine's kernel tables (KERNEL_SET blocks in nr_vulkan_fp16.cpp) are everything a path can load.
#   ptx_v2_k8 : .target sm_75, assembles with -arch=sm_75, only m16n8k8 f16.f16.f16.f16, no sm_80+ instruction
#   ptx_v2    : no FP32-accumulate matmul, no FP8
#   ptx_v1    : only E4M3 matmuls
function Test-KernelSet([string]$setName, [hashtable[]]$rules, [string]$requiredTarget) {
    $engine = [System.IO.File]::ReadAllText((Join-Path $repoRoot "dll\src\nr_vulkan_fp16.cpp"), [System.Text.Encoding]::UTF8)
    $m = [regex]::Match($engine, "(?s)// BEGIN KERNEL_SET $setName\s*\n(.*?)// END KERNEL_SET")
    if (-not $m.Success) { throw "PATH GATE FAILED: KERNEL_SET $setName not found in the engine source" }
    $names = @([regex]::Matches($m.Groups[1].Value, "NR_PTX\(\w+,\s*(\w+),") | ForEach-Object { $_.Groups[1].Value })
    if ($names.Count -lt $(if ($setName -eq "ptx_v2_k8_direct") { 5 } else { 10 })) { throw "PATH GATE FAILED: only $($names.Count) kernels found in KERNEL_SET $setName" }
    foreach ($n in $names) {
        $file = Join-Path $outDir "$n.ptx"
        if (-not (Test-Path $file)) { throw "PATH GATE FAILED ($setName): $n is loaded by the engine but not built" }
        $code = (([System.IO.File]::ReadAllText($file) -split "`r?`n") | Where-Object { $_ -notmatch "^\s*//" }) -join "`n"
        foreach ($rule in $rules) {
            if ($code -match $rule.Rx) { throw "PATH GATE FAILED ($setName): $n contains $($rule.Name)" }
        }
        if ($requiredTarget) {
            if ($code -notmatch "(?m)^\.target $requiredTarget\s*$") { throw "PATH GATE FAILED ($setName): $n is not .target $requiredTarget" }
            if (-not $PtxasPath -or $changed -notcontains $n) { continue }   # unchanged kernels were checked when they were built
            $eap = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            $log = (& $PtxasPath "-arch=$requiredTarget" $file -o (Join-Path $outDir "gate.cubin") 2>&1 | Out-String)
            $rc = $LASTEXITCODE; $ErrorActionPreference = $eap
            if ($rc -ne 0) { throw "PATH GATE FAILED ($setName): $n does not assemble with -arch=${requiredTarget}:`n$log" }
        }
    }
    Write-Host "Path gate OK: $setName, $($names.Count) kernels$(if ($requiredTarget) { ", all .target $requiredTarget" })"
}
$rxF32Acc = @{ Name = "an FP32-accumulate FP16 matmul"; Rx = "mma\.\S*\.f32\.f16\.f16\.f32" }
$rxFp8 = @{ Name = "FP8 (e4m3/e5m2)"; Rx = "e4m3|e5m2" }
Test-KernelSet "ptx_v2_k8" @(
    $rxF32Acc, $rxFp8,
    @{ Name = "m16n8k16"; Rx = "m16n8k16" }, @{ Name = "m16n8k32"; Rx = "m16n8k32" },
    @{ Name = "f16x2 min/max/abs"; Rx = "\b(min|max|abs)(\.\w+)*\.f16x2\b|\babs(\.\w+)*\.f16\b" },
    @{ Name = "cp.async"; Rx = "cp\.async" }, @{ Name = "bf16"; Rx = "bf16" }
) "sm_75"
Test-KernelSet "ptx_v2_k8_old" @(
    $rxF32Acc, $rxFp8,
    @{ Name = "m16n8k16"; Rx = "m16n8k16" }, @{ Name = "m16n8k32"; Rx = "m16n8k32" },
    @{ Name = "f16x2 min/max/abs"; Rx = "\b(min|max|abs)(\.\w+)*\.f16x2\b|\babs(\.\w+)*\.f16\b" },
    @{ Name = "cp.async"; Rx = "cp\.async" }, @{ Name = "bf16"; Rx = "bf16" }
) "sm_75"
Test-KernelSet "ptx_v2_k8_direct" @(
    $rxF32Acc, $rxFp8,
    @{ Name = "m16n8k16"; Rx = "m16n8k16" }, @{ Name = "m16n8k32"; Rx = "m16n8k32" },
    @{ Name = "f16x2 min/max/abs"; Rx = "\b(min|max|abs)(\.\w+)*\.f16x2\b|\babs(\.\w+)*\.f16\b" },
    @{ Name = "cp.async"; Rx = "cp\.async" }, @{ Name = "bf16"; Rx = "bf16" }
) "sm_75"
Test-KernelSet "ptx_v2_k8_i8" @(
    $rxF32Acc, $rxFp8,
    @{ Name = "m16n8k16"; Rx = "m16n8k16" }, @{ Name = "m16n8k32"; Rx = "m16n8k32" },
    @{ Name = "f16x2 min/max/abs"; Rx = "\b(min|max|abs)(\.\w+)*\.f16x2\b|\babs(\.\w+)*\.f16\b" },
    @{ Name = "cp.async"; Rx = "cp\.async" }, @{ Name = "bf16"; Rx = "bf16" }
) "sm_75"
Test-KernelSet "ptx_v2" @($rxF32Acc, $rxFp8, @{ Name = "bf16"; Rx = "bf16" }) ""
Test-KernelSet "ptx_v1" @(@{ Name = "an FP16 matmul"; Rx = "mma\.\S*\.f16\.f16\.f(16|32)\b" }) ""

# Always overwrite dll/src/ptx_embedded.h
[System.IO.File]::WriteAllText($hdrPath, ($headerLines -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))

# Registers and resident blocks per Turing SM of everything the sm_75 paths can load. Fails when a kernel gets worse than recorded.
if ($PtxasPath -and $changed) {
    $bps = (& $python (Join-Path $genDir "blocks_per_sm.py") --check --build $outDir --out (Join-Path (Split-Path -Parent $StatsMd) "blocks_per_sm.md")) -join "`n"
    if ($LASTEXITCODE -ne 0) { throw "BLOCKS-PER-SM GATE FAILED:`n$bps" }
    Write-Host $bps
}

# Always overwrite docs/reports/ptxas_stats.md
$mdLines = @(
    '# Offline `ptxas -v` Statistics (Zero-Spill Gate)',
    '',
    '> **Auto-generated by `tools/ptx_gen/build_ptx.ps1`. Do not edit manually.**  ',
    "> **Assembler:** ``$ptxasVer``  ",
    "> **Baseline PTX target:** ``$TargetArch`` (with ``sm_120`` forward-check)  ",
    '> **Gates:** `spill stores == 0`, `spill loads == 0`, no `DLSS`/`NVIDIA` strings in PTX, SHA-256 parity with `dll/src/ptx_embedded.h`.',
    '',
    "| Kernel | Target | PTX Bytes | PTX SHA-256 | Regs (own) | SMEM (B) | CTAs/SM (own) | cmem[0] (B) | Stack (B) | Spills (st/ld) | Regs (``sm_120``) | CTAs/SM (``sm_120``) | Spills (``sm_120``) |",
    '| --- | :---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |'
)
foreach ($r in $rows) {
    $mdLines += "| ``$($r.Name)`` | ``$($r.Target)`` | $($r.Bytes) | ``$($r.Sha256)`` | $($r.Regs) | $($r.Smem) | $($r.CtaOwn) | $($r.Cmem) | $($r.Stack) | $($r.SpillSt)/$($r.SpillLd) | $($r.Regs120) | $($r.Cta120) | $($r.Spill120) |"
}
$mdLines += ""
[System.IO.File]::WriteAllText($statsMd, ($mdLines -join "`n") + "`n", (New-Object System.Text.UTF8Encoding($false)))

# Cross-verify: every kernel SHA-256 in ptxas_stats.md MUST match ptx_embedded.h verbatim
$hdrContent = [System.IO.File]::ReadAllText($hdrPath, [System.Text.Encoding]::UTF8)
$mdContent  = [System.IO.File]::ReadAllText($statsMd, [System.Text.Encoding]::UTF8)
foreach ($r in $rows) {
    $expectedHdr = "kPtx_$($r.Name)_sha256[] = `"$($r.Sha256)`""
    if (-not $hdrContent.Contains($expectedHdr)) {
        throw "STATS/HEADER MISMATCH: $($r.Name) SHA-256 missing or mismatched in $hdrPath"
    }
    if (-not $mdContent.Contains($r.Sha256)) {
        throw "STATS/HEADER MISMATCH: $($r.Name) SHA-256 missing or mismatched in $statsMd"
    }
}

[System.IO.File]::WriteAllText((Join-Path $outDir "stats.json"), ($rows | ConvertTo-Json), (New-Object System.Text.UTF8Encoding($false)))
Get-ChildItem $outDir -File | Where-Object { $_.Name -like "*.tmp" -or $_.Name -eq "gate.cubin" } | Remove-Item
if ($Reuse) { Write-Host "Changed kernels: $(if ($changed) { $changed -join ', ' } else { 'none' })" }
Write-Host "PTX build OK: $($rows.Count) kernel(s), $(if ($PtxasPath) { 'spills within the limits, ' } else { 'spills NOT checked, ' })hygiene OK, stats/header SHA-256 verified."
